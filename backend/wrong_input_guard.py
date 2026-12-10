import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

BASE_DIR = Path(__file__).resolve().parent.parent
GATE_DIR = BASE_DIR / "models" / "gate"
CUSTOM_ONNX = GATE_DIR / "gatekeeper.onnx"
CUSTOM_META = GATE_DIR / "gatekeeper_meta.json"
WEIGHTS_PATH = GATE_DIR / "mobilenet_v3_small.pt"
LABELS_PATH = GATE_DIR / "imagenet_labels.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

OBVIOUS_NON_MEDICAL_KEYWORDS = (
    "dog", "retriever", "terrier", "shepherd", "poodle", "beagle", "husky", "pug", "spaniel", "hound",
    "cat", "tabby", "kitten", "tiger", "lion", "bear", "elephant", "horse", "cow", "sheep", "goat",
    "monkey", "bird", "eagle", "owl", "parrot", "duck", "chicken", "fish", "shark", "whale",
    "car", "sedan", "convertible", "jeep", "truck", "van", "bus", "train", "taxi", "cab",
    "bicycle", "motorcycle", "scooter", "airplane", "airliner", "boat", "ship", "yacht",
    "laptop", "notebook", "desktop", "monitor", "screen", "keyboard", "mouse", "phone", "ipod",
    "television", "camera", "printer", "router", "watch", "clock",
    "chair", "table", "desk", "sofa", "couch", "bed", "wardrobe", "bookshelf", "lamp",
    "bottle", "cup", "mug", "glass", "plate", "bowl", "fork", "spoon", "knife", "teapot",
    "shirt", "jersey", "suit", "jean", "dress", "shoe", "sneaker", "boot", "sandal", "hat", "cap",
    "sunglasses", "backpack", "handbag", "wallet", "umbrella", "book", "envelope",
    "pizza", "burger", "sandwich", "cake", "ice cream", "banana", "apple", "broccoli",
    "house", "building", "church", "mosque", "castle", "bridge", "tower", "mountain", "beach", "forest",
    "person", "groom", "scuba", "player", "guitar", "piano", "violin", "drum",
)

MEDICAL_LOOKALIKES = {
    "eclipse", "spotlight", "lens cap", "loupe", "petri dish", "bubble", "jellyfish",
    "volcano", "orange", "sea urchin", "gong", "candle", "sunflower", "soccer ball",
    "basketball", "ping-pong ball", "balloon", "tick", "band aid", "sunscreen",
    "earthstar", "truffle", "agaric", "coral fungus", "bolete", "mushroom", "brain coral",
    "velvet", "wool", "dough", "flatworm", "nematode", "sea anemone", "pomegranate", "fig",
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits)
    e = np.exp(s)
    return e / np.sum(e)


class WrongInputGuard:
    def __init__(self):
        GATE_DIR.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cpu")
        self.custom_sess = None
        self.custom_meta = None

        # Auto-use custom 3-class ONNX Gatekeeper (Option 2) if present
        if CUSTOM_ONNX.exists() and CUSTOM_META.exists():
            self.custom_sess = ort.InferenceSession(str(CUSTOM_ONNX), providers=["CPUExecutionProvider"])
            self.custom_meta = json.loads(CUSTOM_META.read_text(encoding="utf-8"))
        elif WEIGHTS_PATH.exists() and LABELS_PATH.exists():
            self.model = mobilenet_v3_small(weights=None)
            self.model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=self.device, weights_only=True))
            self.labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
            self.model.eval()
        else:
            weights = MobileNet_V3_Small_Weights.DEFAULT
            self.model = mobilenet_v3_small(weights=weights)
            self.labels = list(weights.meta["categories"])
            torch.save(self.model.state_dict(), WEIGHTS_PATH)
            LABELS_PATH.write_text(json.dumps(self.labels), encoding="utf-8")
            self.model.eval()

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None

    def _has_face(self, img_bgr: np.ndarray) -> bool:
        if self.face_cascade is None or self.face_cascade.empty():
            return False
        h, w = img_bgr.shape[:2]
        scale = 360.0 / max(h, w)
        small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
        img_area = small.shape[0] * small.shape[1]
        return any((fw * fh) / img_area >= 0.04 for (_, _, fw, fh) in faces)

    def _prep_224(self, img_bgr: np.ndarray, mean: np.ndarray, std: np.ndarray, size: int = 224) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        crop = cv2.resize(img_bgr[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - mean) / std).transpose(2, 0, 1)

    @torch.no_grad()
    def _predict_imagenet_top1(self, img_bgr: np.ndarray) -> tuple[str, float]:
        arr = self._prep_224(img_bgr, IMAGENET_MEAN, IMAGENET_STD, 224)
        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
        probs = self.model(tensor).softmax(dim=1)[0]
        top_prob, top_idx = torch.max(probs, dim=0)
        return self.labels[int(top_idx)], float(top_prob)

    def _check_custom_gate(self, img_bgr: np.ndarray, mode: str) -> tuple[list[str], dict]:
        meta = self.custom_meta
        size = int(meta.get("image_size", 224))
        mean = np.array(meta["mean"], dtype=np.float32)
        std = np.array(meta["std"], dtype=np.float32)
        classes = list(meta["classes"])  # ['other', 'retina', 'skin']

        arr = self._prep_224(img_bgr, mean, std, size)
        logits = self.custom_sess.run(None, {"image": np.ascontiguousarray(arr, dtype=np.float32)[None]})[0].ravel()
        probs = _softmax(logits)
        prob_map = {c: float(p) for c, p in zip(classes, probs)}

        expected = "retina" if mode == "dr" else "skin"
        top_cls = classes[int(np.argmax(probs))]
        top_prob = float(np.max(probs))
        metrics = {
            "gatekeeper_mode": "custom_3class_onnx",
            "gatekeeper_top": f"{top_cls} ({top_prob * 100:.0f}%)",
            "gatekeeper_expected_prob": f"{prob_map.get(expected, 0.0) * 100:.0f}%",
        }

        errors = []
        other_p = prob_map.get("other", 0.0)
        expected_p = prob_map.get(expected, 0.0)
        opposite = "skin" if expected == "retina" else "retina"
        opposite_p = prob_map.get(opposite, 0.0)

        if other_p >= 0.60 or (top_cls == "other" and other_p >= 0.45):
            errors.append(
                f"Wrong image type: photo looks like a non-medical / everyday object ({other_p * 100:.0f}% confidence)."
            )
        elif opposite_p >= 0.70 and expected_p < 0.25:
            tab = "Skin Lesion" if opposite == "skin" else "Retina (DR)"
            errors.append(
                f"Cross-modality mismatch: this looks like a {opposite} photo ({opposite_p * 100:.0f}%), not {expected}. Switch to the {tab} tab."
            )
        return errors, metrics

    def check(self, img_bgr: np.ndarray, mode: str, quality_metrics: Optional[dict] = None) -> dict:
        errors = []
        meta = {}
        q = quality_metrics or {}

        if self._has_face(img_bgr):
            errors.append(
                "Human face / selfie detected. Upload a close-up skin lesion or retinal fundus photo instead."
            )
            meta["face_detected"] = True

        if self.custom_sess is not None:
            c_errs, c_meta = self._check_custom_gate(img_bgr, mode)
            errors.extend(c_errs)
            meta.update(c_meta)
            return {"passed": len(errors) == 0, "errors": errors, "metrics": meta}

        # Fallback (Option 3) before custom gatekeeper.onnx is added
        label, prob = self._predict_imagenet_top1(img_bgr)
        meta["gatekeeper_mode"] = "imagenet_fallback"
        meta["gatekeeper_top_object"] = f"{label} ({prob * 100:.0f}%)"

        low = label.lower()
        is_obvious = any(kw in low for kw in OBVIOUS_NON_MEDICAL_KEYWORDS)
        target_name = "retinal fundus photo" if mode == "dr" else "close-up skin lesion photo"

        if mode == "dr" and q.get("looks_like_fundus", False):
            should_reject = (is_obvious and prob >= 0.45) or (low not in MEDICAL_LOOKALIKES and prob >= 0.78)
        else:
            should_reject = (is_obvious and prob >= 0.35) or (low not in MEDICAL_LOOKALIKES and prob >= 0.55)

        if should_reject:
            errors.append(
                f"Wrong image type: photo looks like '{label}' ({prob * 100:.0f}% confidence), not a {target_name}."
            )

        return {"passed": len(errors) == 0, "errors": errors, "metrics": meta}