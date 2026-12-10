import cv2
import numpy as np


def _is_screenshot_or_doc(small_bgr: np.ndarray, gray: np.ndarray) -> bool:
    """Detects slides, text screenshots, or white/black UI documents."""
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    extreme_bw = float(((gray > 245) | (gray < 10)).mean())
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float((edges > 0).mean())
    return (extreme_bw > 0.55 and mean_sat < 22.0) or (
        extreme_bw > 0.45 and edge_density > 0.12 and mean_sat < 28.0
    )


def _find_fundus_mask(gray: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Separates the circular retina from black OR white background corners.
    Returns (active_retina_mask, dark_corners_count, white_corners_count).
    """
    h, w = gray.shape[:2]
    m = max(4, min(h, w) // 35)
    c = max(8, min(h, w) // 16)

    corner_patches = [
        gray[m:m + c, m:m + c],
        gray[m:m + c, w - m - c:w - m],
        gray[h - m - c:h - m, m:m + c],
        gray[h - m - c:h - m, w - m - c:w - m],
    ]
    dark_corners = sum(1 for p in corner_patches if p.size > 0 and p.mean() < 45)
    white_corners = sum(1 for p in corner_patches if p.size > 0 and p.mean() > 230)

    active = gray > 12
    if white_corners >= 2:
        bright_bg = (gray > 230).astype(np.uint8) * 255
        flood = bright_bg.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        for sx, sy in [(m, m), (w - 1 - m, m), (m, h - 1 - m), (w - 1 - m, h - 1 - m)]:
            if flood[sy, sx] == 255:
                cv2.floodFill(flood, ff_mask, (sx, sy), 128)
        active = active & ~(flood == 128)

    return active, dark_corners, white_corners


def check_image_quality(img_bgr: np.ndarray, mode: str) -> dict:
    """
    Hardened image quality + cross-modality validator before ONNX inference.
    mode: 'dr' or 'skin'
    """
    errors = []
    warnings = []

    if img_bgr is None or img_bgr.size == 0:
        return {"passed": False, "errors": ["Could not decode image file."], "warnings": [], "metrics": {}}

    h, w = img_bgr.shape[:2]

    if min(h, w) < 180:
        errors.append(f"Resolution too low ({w}x{h}). Minimum 180x180 required.")

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)))
    if color_diff < 4.5:
        errors.append("Grayscale or monochrome image detected. A colour photo is required.")

    scale = 384.0 / max(h, w)
    small = cv2.resize(
        img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = small.shape[:2]

    if _is_screenshot_or_doc(small, gray):
        errors.append("Document or screenshot detected — upload a real medical camera photo.")

    if mode == "dr":
        active_mask, dark_corners, white_corners = _find_fundus_mask(gray)
        uniform_corners = max(dark_corners, white_corners)
        active_ratio = float(active_mask.mean())

        if active_ratio < 0.15:
            errors.append("Image is mostly blank/black. Retake retina photo.")
            brightness, clipped_white, blur_var, red_blue_ratio = 0.0, 0.0, 0.0, 0.0
            looks_like_fundus = False
        else:
            active_gray = gray[active_mask]
            brightness = float(active_gray.mean())
            clipped_white = float((active_gray > 248).mean())

            eroded = cv2.erode(active_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            blur_var = float(lap[eroded].var()) if eroded.any() else float(lap.var())

            sb, sg, sr = cv2.split(small.astype(np.float32))
            mean_r = float(sr[active_mask].mean())
            mean_g = float(sg[active_mask].mean())
            mean_b = float(sb[active_mask].mean()) + 1e-5
            red_blue_ratio = mean_r / mean_b

            side_pad = max(6, sw // 16)
            dark_sides = (gray[:, :side_pad].mean() < 45) and (gray[:, -side_pad:].mean() < 45)
            white_sides = (gray[:, :side_pad].mean() > 230) and (gray[:, -side_pad:].mean() > 230)
            has_fundus_frame = (uniform_corners >= 2) or dark_sides or white_sides

            looks_like_fundus = bool(
                has_fundus_frame and red_blue_ratio >= 1.45 and mean_r >= mean_g * 0.92 and 25 <= brightness <= 230
            )

            if brightness < 28:
                errors.append("Retina photo is too dark. Increase illumination and retake.")
            elif brightness > 228 or clipped_white > 0.22:
                errors.append("Retina photo is over-exposed / has severe glare. Retake.")

            if blur_var < 4.5:
                errors.append("Retina photo is too blurry or flat. Focus clearly and retake.")
            elif blur_var < 12.0:
                warnings.append(
                    "Retina photo looks slightly soft or hazy (can happen with cataract or eye bleeding) — retake if possible, or refer."
                )
            elif blur_var > 4500.0:
                errors.append("Extreme digital noise or corrupted image detected.")

            if red_blue_ratio < 1.20 or mean_r < mean_g * 0.88:
                errors.append("Image colour does not match a retinal fundus photo (possible wrong image type).")

            if not has_fundus_frame:
                errors.append(
                    "No circular fundus border detected — verify this is a retina photo, not skin or another object."
                )

        metrics = {
            "width": w,
            "height": h,
            "brightness": round(brightness, 1),
            "clipped_white_pct": round(clipped_white * 100, 1),
            "blur_score": round(blur_var, 1),
            "color_score": round(color_diff, 1),
            "red_blue_ratio": round(red_blue_ratio, 2),
            "fundus_corners": uniform_corners,
            "looks_like_fundus": looks_like_fundus,
        }

    else:  # skin
        brightness = float(gray.mean())
        clipped_white = float((gray > 248).mean())
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if brightness < 40:
            errors.append("Skin photo is too dark. Use better lighting and retake.")
        elif brightness > 235 or clipped_white > 0.30:
            errors.append("Skin photo is over-exposed / washed out. Retake without harsh flash.")

        if blur_var < 10.0:
            errors.append("Skin photo is too blurry or blank. Focus on the lesion and retake.")
        elif blur_var > 4500.0:
            errors.append("Extreme digital noise or corrupted image detected.")

        active_mask, dark_corners, white_corners = _find_fundus_mask(gray)
        if max(dark_corners, white_corners) == 4 and active_mask.mean() > 0.25:
            sb, sg, sr = cv2.split(small.astype(np.float32))
            mean_r = float(sr[active_mask].mean())
            mean_b = float(sb[active_mask].mean()) + 1e-5
            if mean_r > 100 and mean_b < 55 and (mean_r / mean_b) > 2.3:
                errors.append(
                    "Cross-modality mismatch: this looks like a retinal fundus photo. Switch to the Retina (DR) tab."
                )

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        non_skin_scene = (
            ((h_ch >= 85) & (h_ch <= 135) & (s_ch > 35) & (v_ch > 40)) |
            ((h_ch >= 36) & (h_ch <= 84) & (s_ch > 45) & (v_ch > 40))
        )
        non_skin_pct = float(non_skin_scene.mean())
        if non_skin_pct > 0.20:
            errors.append(
                f"Non-skin background detected ({non_skin_pct * 100:.0f}% blue/green scene). "
                "Upload a close-up photo of the skin lesion."
            )

        b_pad = max(10, min(sh, sw) // 9)
        center_gray = gray[b_pad:-b_pad, b_pad:-b_pad] if min(sh, sw) > 2 * b_pad else gray
        center_std = float(center_gray.std())

        edge_strips = {
            "top": gray[:b_pad, :],
            "bottom": gray[-b_pad:, :],
            "left": gray[:, :b_pad],
            "right": gray[:, -b_pad:],
        }
        dark_edge_sides = [
            side for side, strip in edge_strips.items()
            if float((strip < max(45.0, float(center_gray.mean()) - 65.0)).mean()) > 0.30
        ]
        if 1 <= len(dark_edge_sides) <= 2:
            warnings.append(
                f"Dark shadow or object near the {'/'.join(dark_edge_sides)} edge — keep fingers and shadows out of frame."
            )

        if center_std < 9.0:
            warnings.append(
                "Very low lesion contrast in the centre — ensure the skin spot is centred and sharply focused."
            )

        metrics = {
            "width": w,
            "height": h,
            "brightness": round(brightness, 1),
            "clipped_white_pct": round(clipped_white * 100, 1),
            "blur_score": round(blur_var, 1),
            "color_score": round(color_diff, 1),
            "non_skin_scene_pct": round(non_skin_pct * 100, 1),
            "center_contrast": round(center_std, 1),
        }

    return {"passed": len(errors) == 0, "errors": errors, "warnings": warnings, "metrics": metrics}