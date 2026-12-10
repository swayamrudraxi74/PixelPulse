import cv2, numpy as np
IMG = 384

def preprocess_fundus(img_bgr, size=IMG):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 10)
    if len(ys) > 0:
        img_bgr = img_bgr[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    img_bgr = cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(img_bgr, (0, 0), size / 30)
    out = cv2.addWeighted(img_bgr, 4, blur, -4, 128)
    mask = (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) > 10).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    out[mask == 0] = 128
    canvas = np.full((size, size, 3), 128, np.uint8)
    oh, ow = out.shape[:2]
    y0, x0 = (size - oh) // 2, (size - ow) // 2
    canvas[y0:y0 + oh, x0:x0 + ow] = out
    return canvas
