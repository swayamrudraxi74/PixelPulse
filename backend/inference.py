import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
DR_DIR = BASE_DIR / "models" / "dr"
SKIN_DIR = BASE_DIR / "models" / "skin"

DISCLAIMER_EN = "AI Screening Aid Only — Not a Medical Diagnosis. A qualified doctor must confirm."
DISCLAIMER_KN = "ಇದು AI ತಪಾಸಣಾ ಸಹಾಯಕ ಮಾತ್ರ, ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ. ದೃಢೀಕರಣಕ್ಕಾಗಿ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ."

DR_GRADE_INFO = {
    0: {
        "sci_en": "No Diabetic Retinopathy (No DR)",
        "plain_en": "Healthy-Looking Retina",
        "meaning_en": "The back of the eye (retina) looks clear with no visible signs of diabetes-related blood vessel damage.",
        "why_how_en": "Right now the tiny blood vessels feeding your eye look healthy. In diabetes, high blood sugar over years can slowly weaken these hair-thin vessels—so keeping sugar and blood pressure controlled keeps them safe.",
        "kn": "ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ ಇಲ್ಲ (ಕಣ್ಣಿನ ಹಿಂಭಾಗ ಸಾಮಾನ್ಯವಾಗಿದೆ)",
    },
    1: {
        "sci_en": "Mild Non-Proliferative Diabetic Retinopathy (Mild DR)",
        "plain_en": "Early / Mild Eye Vessel Changes",
        "meaning_en": "Tiny weak spots (microaneurysms) may be starting in the fine blood vessels of the eye. Good blood sugar control helps prevent worsening.",
        "why_how_en": "When blood sugar stays high for months or years, it gently weakens the thin walls of tiny blood vessels at the back of the eye. Tiny balloon-like bulges form first—usually with zero pain or blurriness.",
        "kn": "ಸೌಮ್ಯ ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ (ಆರಂಭಿಕ ಕಣ್ಣಿನ ರಕ್ತನಾಳದ ಬದಲಾವಣೆ)",
    },
    2: {
        "sci_en": "Moderate Non-Proliferative Diabetic Retinopathy (Moderate DR)",
        "plain_en": "Moderate Retinal Blood Vessel Damage",
        "meaning_en": "Small blood vessels at the back of the eye may be swelling or leaking tiny drops of blood or fluid. An eye doctor should check soon.",
        "why_how_en": "Long-term high blood sugar and blood pressure strain the delicate blood vessels at the back of the eye until they swell and leak tiny drops of blood, protein, or fluid onto the retina—which show up as small yellow or red spots.",
        "kn": "ಮಧ್ಯಮ ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ (ಕಣ್ಣಿನ ರಕ್ತನಾಳಗಳಲ್ಲಿ ಸೋರಿಕೆ ಶಂಕೆ)",
    },
    3: {
        "sci_en": "Severe Non-Proliferative Diabetic Retinopathy (Severe DR)",
        "plain_en": "Heavy Retinal Damage (High Vision Risk)",
        "meaning_en": "Many tiny blood vessels inside the eye appear blocked or bleeding, reducing oxygen to the retina. Urgent eye-specialist care is needed.",
        "why_how_en": "Ongoing high blood sugar damages and blocks many small retinal blood vessels, starving parts of the eye of fresh blood and oxygen. The eye reacts by sending emergency signals to grow fragile replacement vessels.",
        "kn": "ತೀವ್ರ ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ (ದೃಷ್ಟಿಗೆ ಅಪಾಯ — ತಕ್ಷಣ ವೈದ್ಯರ ಭೇಟಿ ಅಗತ್ಯ)",
    },
    4: {
        "sci_en": "Proliferative Diabetic Retinopathy (Proliferative DR)",
        "plain_en": "Advanced Sight-Threatening Eye Damage",
        "meaning_en": "Advanced diabetes eye damage where fragile abnormal blood vessels can grow and bleed inside the eye, risking sudden vision loss. Immediate specialist care is required.",
        "why_how_en": "Because normal eye vessels became blocked from long-standing diabetes, the eye tries to rescue itself by growing thin, weak new blood vessels. These fragile vessels easily burst, bleed inside the eye, or pull on the retina.",
        "kn": "ಅತಿ ತೀವ್ರ ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ (ತುರ್ತು ಕಣ್ಣಿನ ತಜ್ಞರ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯ)",
    },
}

SKIN_CLASS_INFO = {
    "mel": {
        "sci_en": "Melanoma",
        "plain_en": "Serious Skin Cancer Risk",
        "meaning_en": "A potentially dangerous dark or irregular skin growth that can spread if not caught early. Must be checked urgently by a skin specialist.",
        "why_how_en": "Pigment cells (melanocytes) normally give skin its colour. Years of strong sunlight (UV rays), sunburns, or genetic factors can damage their DNA, causing them to grow out of control into an uneven, changing dark or multi-coloured spot.",
        "kn": "ಮೆಲನೋಮಾ (ಗಂಭೀರ ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್ ಶಂಕೆ — ತುರ್ತು ತಪಾಸಣೆ ಅಗತ್ಯ)",
    },
    "bcc": {
        "sci_en": "Basal Cell Carcinoma",
        "plain_en": "Common Slow-Growing Skin Cancer",
        "meaning_en": "A common localized skin cancer that often looks like a pearly bump or non-healing sore. Very treatable when checked early by a dermatologist.",
        "why_how_en": "Years of daily outdoor sunlight slowly damage the base layer of surface skin cells. Instead of renewing normally, these cells gradually build up into a shiny bump or a sore that crusts over and does not fully heal.",
        "kn": "ಬೇಸಲ್ ಸೆಲ್ ಕಾರ್ಸಿನೋಮಾ (ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್ ಶಂಕೆ — ತಜ್ಞರ ತಪಾಸಣೆ ಅಗತ್ಯ)",
    },
    "scc": {
        "sci_en": "Squamous Cell Carcinoma",
        "plain_en": "Invasive Sun-Related Skin Cancer",
        "meaning_en": "A skin cancer often appearing as a firm red bump, scaly crust, or non-healing sore on sun-exposed skin. Requires specialist evaluation.",
        "why_how_en": "Long-term strong sun exposure—or old unhealed scars and burns—can damage the flat outer layer of skin cells. These cells multiply abnormally, forming a firm, rough, scaly patch or ulcer that can grow deeper if untreated.",
        "kn": "ಸ್ಕ್ವಾಮಸ್ ಸೆಲ್ ಕಾರ್ಸಿನೋಮಾ (ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್ ಶಂಕೆ — ತಜ್ಞರ ತಪಾಸಣೆ ಅಗತ್ಯ)",
    },
    "akiec": {
        "sci_en": "Actinic Keratosis / Intraepithelial Carcinoma",
        "plain_en": "Pre-Cancerous Sun-Damaged Skin Spot",
        "meaning_en": "A rough or scaly patch caused by sun damage that can slowly turn into skin cancer over time if left untreated.",
        "why_how_en": "Repeated exposure to harsh sunlight over many years damages the outer skin layer on sun-exposed areas (like the face, neck, forearms, or hands). The skin reacts by forming dry, rough, scaly patches that can progress slowly.",
        "kn": "ಆಕ್ಟಿನಿಕ್ ಕೆರಾಟೋಸಿಸ್ (ಕ್ಯಾನ್ಸರ್ ಪೂರ್ವ ಚರ್ಮದ ಕಲೆ)",
    },
    "nv": {
        "sci_en": "Melanocytic Nevus",
        "plain_en": "Common Harmless Mole",
        "meaning_en": "An ordinary, non-cancerous mole made of normal skin pigment cells. Usually harmless unless it changes in size, shape, colour, or bleeds.",
        "why_how_en": "Normal pigment-producing cells in the skin naturally gather together in a small cluster—usually shaped by genetics and normal everyday sun exposure—forming an even, harmless mole.",
        "kn": "ಸಾಮಾನ್ಯ ಮಚ್ಚೆ (ಹಾನಿಕರವಲ್ಲದ ಮಚ್ಚೆ)",
    },
    "bkl": {
        "sci_en": "Benign Keratosis-like Lesion",
        "plain_en": "Harmless Age / Rough Skin Spot",
        "meaning_en": "A non-cancerous rough, flat, or slightly raised skin mark (such as a common age spot). Generally harmless, though a doctor can verify if irritated.",
        "why_how_en": "As skin matures or reacts to past sun exposure, harmless surface skin cells sometimes build up slightly thicker in one spot, creating a rough or stuck-on age mark. It is not cancer and does not spread.",
        "kn": "ಹಾನಿಕರವಲ್ಲದ ಕೆರಾಟೋಸಿಸ್ (ಸಾಮಾನ್ಯ ಚರ್ಮದ ಕಲೆ)",
    },
    "df": {
        "sci_en": "Dermatofibroma",
        "plain_en": "Harmless Firm Skin Bump",
        "meaning_en": "A small, firm, non-cancerous knot under the skin, often developing after a minor insect bite or scratch.",
        "why_how_en": "Often triggered by a tiny past injury—such as an insect bite, thorn prick, or minor scratch—the skin's repair cells over-heal slightly beneath the surface, leaving a small, firm, harmless bump.",
        "kn": "ಡರ್ಮಟೊಫೈಬ್ರೋಮಾ (ಹಾನಿಕರವಲ್ಲದ ಗಟ್ಟಿ ಗಂಟು)",
    },
    "vasc": {
        "sci_en": "Vascular Lesion",
        "plain_en": "Harmless Blood Vessel Spot",
        "meaning_en": "A red or purple skin spot caused by a tiny cluster of harmless surface blood vessels (like a small cherry spot).",
        "why_how_en": "Tiny blood vessels (capillaries) just beneath the skin surface occasionally widen or bunch together naturally with age or genetics, forming a harmless bright red or purple spot.",
        "kn": "ರಕ್ತನಾಳದ ಕಲೆ (ಹಾನಿಕರವಲ್ಲದ ಕೆಂಪು ಮಚ್ಚೆ)",
    },
}

TRIAGE_META = {
    "NORMAL": {
        "color": "green",
        "label_en": "Normal — Routine Rescreening",
        "label_kn": "ಸಾಮಾನ್ಯ — ನಿಯಮಿತ ಮರು-ತಪಾಸಣೆ",
    },
    "MONITOR": {
        "color": "amber",
        "label_en": "Monitor — Follow-up Recommended",
        "label_kn": "ನಿಗಾ ವಹಿಸಿ — ಮುಂದಿನ ತಪಾಸಣೆ ಅಗತ್ಯ",
    },
    "REFER": {
        "color": "orange",
        "label_en": "Refer to Specialist",
        "label_kn": "ತಜ್ಞ ವೈದ್ಯರಿಗೆ ಕಳುಹಿಸಿ",
    },
    "REFER_URGENT": {
        "color": "red",
        "label_en": "Refer Urgently to Specialist",
        "label_kn": "ತುರ್ತು ತಜ್ಞ ವೈದ್ಯರಿಗೆ ಕಳುಹಿಸಿ",
    },
}


def _load_preprocess_fundus():
    spec = importlib.util.spec_from_file_location("preprocess_fundus", DR_DIR / "preprocess_fundus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.preprocess_fundus


def _strip_white_fundus_corners(img_bgr: np.ndarray) -> np.ndarray:
    """Converts outer white webpage corners (if any) to black so preprocess_fundus crops cleanly."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    c = max(6, min(h, w) // 18)
    corners = [gray[:c, :c], gray[:c, -c:], gray[-c:, :c], gray[-c:, -c:]]
    if sum(1 for k in corners if k.mean() > 230) < 2:
        return img_bgr
    bright = (gray > 230).astype(np.uint8) * 255
    flood = bright.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[sy, sx] == 255:
            cv2.floodFill(flood, ff, (sx, sy), 128)
    out = img_bgr.copy()
    out[flood == 128] = 0
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class ScreeningEngine:
    def __init__(self):
        self.dr_meta = json.loads((DR_DIR / "dr_meta.json").read_text())
        self.dr_mean = np.array(self.dr_meta["mean"], dtype=np.float32)
        self.dr_std = np.array(self.dr_meta["std"], dtype=np.float32)
        self.dr_cutoff = float(self.dr_meta["refer_cutoff"])
        self.preprocess_fundus = _load_preprocess_fundus()

        self.dr_b0 = ort.InferenceSession(str(DR_DIR / "dr_b0.onnx"), providers=["CPUExecutionProvider"])
        self.dr_b3 = ort.InferenceSession(str(DR_DIR / "dr_b3.onnx"), providers=["CPUExecutionProvider"])

        self.skin_meta = json.loads((SKIN_DIR / "skin_meta.json").read_text())
        self.skin_mean = np.array(self.skin_meta["mean"], dtype=np.float32)
        self.skin_std = np.array(self.skin_meta["std"], dtype=np.float32)
        self.skin_size = int(self.skin_meta["image_size"])
        self.skin_classes = list(self.skin_meta["classes"])
        self.skin_risky = list(self.skin_meta["risky"])
        self.skin_cutoff = float(self.skin_meta["refer_cutoff"])
        self.skin_domain = self.skin_meta.get("domain", "HAM10000")

        self.skin_b0 = ort.InferenceSession(str(SKIN_DIR / "skin_b0.onnx"), providers=["CPUExecutionProvider"])

    def _prep_dr(self, img_bgr: np.ndarray) -> np.ndarray:
        cleaned = _strip_white_fundus_corners(img_bgr)
        p = self.preprocess_fundus(cleaned)
        p = cv2.imdecode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - self.dr_mean) / self.dr_std).transpose(2, 0, 1)

    def _run_dr_session(self, sess: ort.InferenceSession, tensor: np.ndarray) -> float:
        out = sess.run(None, {"image": np.ascontiguousarray(tensor, dtype=np.float32)[None]})[0]
        return float(out.ravel()[0])

    def predict_dr(self, img_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        x = self._prep_dr(img_bgr)
        views = [x, x[:, :, ::-1], x[:, ::-1, :]]

        b0_mean = float(np.mean([self._run_dr_session(self.dr_b0, v) for v in views]))
        b3_mean = float(np.mean([self._run_dr_session(self.dr_b3, v) for v in views]))
        severity = float((b0_mean + b3_mean) / 2.0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not np.isfinite(severity) or severity < -0.5 or severity > 5.0:
            return {
                "valid_prediction": False,
                "error": f"Abnormal model output ({severity:.2f}). Image may be corrupted, glared, or not a retina.",
                "inference_ms": elapsed_ms,
            }

        disagree = abs(b0_mean - b3_mean) >= 1.0
        grade = int(np.digitize(severity, [0.5, 1.5, 2.5, 3.5]))
        info = DR_GRADE_INFO[grade]

        if severity >= 2.5:
            triage = "REFER_URGENT"
        elif severity >= self.dr_cutoff or disagree:
            triage = "REFER"
        elif severity >= 0.5:
            triage = "MONITOR"
        else:
            triage = "NORMAL"

        notes = []
        if disagree:
            notes.append(f"The two AI eye models disagreed (B0={b0_mean:.2f}, B3={b3_mean:.2f}); referred for patient safety.")

        return {
            "valid_prediction": True,
            "scan_type": "dr",
            "triage": triage,
            **TRIAGE_META[triage],
            "severity_score": round(severity, 3),
            "estimated_grade": grade,
            "grade_label_en": info["sci_en"],
            "grade_label_kn": info["kn"],
            "plain_title_en": info["plain_en"],
            "plain_meaning_en": info["meaning_en"],
            "why_how_en": info["why_how_en"],
            "refer_cutoff": self.dr_cutoff,
            "model_scores": {"b0": round(b0_mean, 3), "b3": round(b3_mean, 3)},
            "models_disagreed": disagree,
            "notes": notes,
            "inference_ms": elapsed_ms,
            "disclaimer_en": DISCLAIMER_EN,
            "disclaimer_kn": DISCLAIMER_KN,
        }

    def _prep_skin(self, img_bgr: np.ndarray) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        crop = cv2.resize(img_bgr[y0:y0 + s, x0:x0 + s], (self.skin_size, self.skin_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - self.skin_mean) / self.skin_std).transpose(2, 0, 1)

    def predict_skin(self, img_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        x = self._prep_skin(img_bgr)
        views = [x, x[:, :, ::-1], x[:, ::-1, :]]

        probs_list = []
        for v in views:
            logits = self.skin_b0.run(None, {"image": np.ascontiguousarray(v, dtype=np.float32)[None]})[0].ravel()
            probs_list.append(_softmax(logits))

        probs = np.mean(probs_list, axis=0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not np.all(np.isfinite(probs)):
            return {
                "valid_prediction": False,
                "error": "Numerical error during inference — please refer patient or retake photo.",
                "inference_ms": elapsed_ms,
            }

        prob_map = {cls: round(float(p), 4) for cls, p in zip(self.skin_classes, probs)}
        risky_score = float(sum(prob_map[c] for c in self.skin_risky))
        top_idx = int(np.argmax(probs))
        top_class = self.skin_classes[top_idx]
        info = SKIN_CLASS_INFO.get(
            top_class,
            {
                "sci_en": top_class.upper(),
                "plain_en": "Skin Lesion",
                "meaning_en": "Consult a dermatologist.",
                "why_how_en": "Skin spots can form from sun exposure, pigment changes, or minor skin irritation.",
                "kn": top_class,
            },
        )

        if risky_score >= 0.30 or top_class in self.skin_risky:
            triage = "REFER_URGENT"
        elif risky_score >= self.skin_cutoff:
            triage = "REFER"
        elif risky_score >= 0.015:
            triage = "MONITOR"
        else:
            triage = "NORMAL"

        if triage in ("REFER", "REFER_URGENT") and top_class not in self.skin_risky:
            meaning = (
                f"The spot looks most like a {info['plain_en'].lower()} ({info['sci_en']}), "
                f"HOWEVER the combined skin-cancer risk score ({risky_score * 100:.1f}%) is above our safety limit "
                f"({self.skin_cutoff * 100:.2f}%). A skin doctor should examine it to be completely safe."
            )
            why_how = (
                f"{info['why_how_en']} However, because early sun-damaged or risky spots can sometimes look similar "
                f"to ordinary moles in a photo, our safety model flags any elevated risk score for a doctor's close look."
            )
        else:
            meaning = info["meaning_en"]
            why_how = info["why_how_en"]

        if "PAD-UFES-20" in self.skin_domain:
            notes = ["Trained on both dermoscope (HAM10000) and clinical smartphone lesions (PAD-UFES-20). Always confirm with a doctor."]
        else:
            notes = ["Note: Trained on magnified dermatoscope photos (HAM10000); normal phone photos or infections/blisters may look unfamiliar — always confirm with a doctor."]

        return {
            "valid_prediction": True,
            "scan_type": "skin",
            "triage": triage,
            **TRIAGE_META[triage],
            "risky_probability": round(risky_score, 4),
            "refer_cutoff": round(self.skin_cutoff, 5),
            "top_class": top_class,
            "top_class_label_en": info["sci_en"],
            "top_class_label_kn": info["kn"],
            "plain_title_en": info["plain_en"],
            "plain_meaning_en": meaning,
            "why_how_en": why_how,
            "top_class_probability": round(float(probs[top_idx]), 4),
            "class_probabilities": prob_map,
            "notes": notes,
            "inference_ms": elapsed_ms,
            "disclaimer_en": DISCLAIMER_EN,
            "disclaimer_kn": DISCLAIMER_KN,
        }