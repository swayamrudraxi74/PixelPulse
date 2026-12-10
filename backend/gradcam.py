import base64
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DR_DIR = BASE_DIR / "models" / "dr"
SKIN_DIR = BASE_DIR / "models" / "skin"


def _load_preprocess_fundus():
    spec = importlib.util.spec_from_file_location("preprocess_fundus", DR_DIR / "preprocess_fundus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.preprocess_fundus


def _align_fundus_colour(img_bgr: np.ndarray, size: int = 384) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 10)
    if len(ys) > 0:
        img_bgr = img_bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    resized = cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    oh, ow = resized.shape[:2]
    y0, x0 = (size - oh) // 2, (size - ow) // 2
    canvas[y0:y0 + oh, x0:x0 + ow] = resized
    return canvas


def _crop_skin_colour(img_bgr: np.ndarray, size: int = 256) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img_bgr[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)


class GradCAMEngine:
    def __init__(self):
        self.device = torch.device("cpu")
        self.preprocess_fundus = _load_preprocess_fundus()

        self.dr_meta = json.loads((DR_DIR / "dr_meta.json").read_text())
        self.dr_mean = np.array(self.dr_meta["mean"], dtype=np.float32)
        self.dr_std = np.array(self.dr_meta["std"], dtype=np.float32)

        self.dr_model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
        self.dr_model.load_state_dict(torch.load(DR_DIR / "dr_b0.pt", map_location=self.device, weights_only=True))
        self.dr_model.eval()

        self.skin_meta = json.loads((SKIN_DIR / "skin_meta.json").read_text())
        self.skin_mean = np.array(self.skin_meta["mean"], dtype=np.float32)
        self.skin_std = np.array(self.skin_meta["std"], dtype=np.float32)
        self.skin_size = int(self.skin_meta["image_size"])
        self.skin_classes = list(self.skin_meta["classes"])
        self.risky_indices = [self.skin_classes.index(c) for c in self.skin_meta["risky"]]

        self.skin_model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(self.skin_classes))
        self.skin_model.load_state_dict(torch.load(SKIN_DIR / "skin_b0.pt", map_location=self.device, weights_only=True))
        self.skin_model.eval()

    def _compute_cam(self, model: torch.nn.Module, tensor: torch.Tensor, target_fn) -> np.ndarray:
        activations = {}

        def fwd_hook(_module, _inp, output):
            activations["value"] = output
            output.retain_grad()

        handle = model.conv_head.register_forward_hook(fwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            out = model(tensor)
            score = target_fn(out)
            score.backward()

            acts = activations["value"].detach()[0]
            grads = activations["value"].grad.detach()[0]
            weights = grads.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            return cam
        finally:
            handle.remove()

    def _analyze_focus(self, cam_resized: np.ndarray) -> dict:
        """
        Checks whether the hottest Grad-CAM region sits on the outer 18% border
        (e.g., a fingertip, ruler, or shadow) rather than a centred lesion.
        """
        h, w = cam_resized.shape[:2]
        hot = cam_resized >= 0.65
        if not hot.any():
            return {"border_focus_pct": 0.0, "border_distracted": False}

        pad_y, pad_x = int(h * 0.18), int(w * 0.18)
        center_mask = np.zeros((h, w), dtype=bool)
        center_mask[pad_y:h - pad_y, pad_x:w - pad_x] = True

        hot_in_border = float((hot & ~center_mask).sum()) / float(hot.sum())
        return {
            "border_focus_pct": round(hot_in_border * 100.0, 1),
            "border_distracted": hot_in_border >= 0.60,
        }

    def _overlay(self, base_bgr: np.ndarray, cam: np.ndarray, mask_black: bool = False) -> tuple[np.ndarray, dict]:
        h, w = base_bgr.shape[:2]
        cam_resized = np.clip(cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        cam_info = self._analyze_focus(cam_resized)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        blended = cv2.addWeighted(base_bgr, 0.58, heatmap, 0.42, 0)
        if mask_black:
            bg = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY) <= 10
            blended[bg] = 0
        return blended, cam_info

    @staticmethod
    def to_base64_png(img_bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:
            return ""
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def generate_dr(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        from inference import _strip_white_fundus_corners
        img_bgr = _strip_white_fundus_corners(img_bgr)
        proc = self.preprocess_fundus(img_bgr)
        proc = cv2.imdecode(cv2.imencode(".jpg", proc, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        arr = ((rgb - self.dr_mean) / self.dr_std).transpose(2, 0, 1)
        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)

        cam = self._compute_cam(self.dr_model, tensor, target_fn=lambda out: out.squeeze())
        aligned_orig = _align_fundus_colour(img_bgr, size=384)
        overlay, cam_info = self._overlay(aligned_orig, cam, mask_black=True)
        return aligned_orig, overlay, cam_info

    def generate_skin(self, img_bgr: np.ndarray, focus_risky: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
        crop = _crop_skin_colour(img_bgr, size=self.skin_size)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        arr = ((rgb - self.skin_mean) / self.skin_std).transpose(2, 0, 1)
        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)

        if focus_risky:
            target_fn = lambda out: out[0, self.risky_indices].sum()
        else:
            target_fn = lambda out: out[0, out.argmax(dim=1).item()]

        cam = self._compute_cam(self.skin_model, tensor, target_fn=target_fn)
        overlay, cam_info = self._overlay(crop, cam, mask_black=False)
        return crop, overlay, cam_info