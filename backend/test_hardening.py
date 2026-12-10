import json
import urllib.request
import uuid
import cv2
import numpy as np

BASE = "http://127.0.0.1:8000"


def post_image(mode: str, img_bgr: np.ndarray) -> dict:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    boundary = uuid.uuid4().hex
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"patient_name\"\r\n\r\nAutoTest\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.png\"\r\nContent-Type: image/png\r\n\r\n".encode()
        + buf.tobytes()
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{BASE}/screen/{mode}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


# 1. Health check
health = json.loads(urllib.request.urlopen(f"{BASE}/health", timeout=10).read().decode())
print("HEALTH:", health)
assert health["offline_ready"] and health["gradcam_ready"] and health["gatekeeper_ready"], "Not all engines loaded!"

# Build 10 synthetic attack images
rng = np.random.RandomState(42)

black = np.zeros((400, 400, 3), np.uint8)
white = np.full((400, 400, 3), 255, np.uint8)
noise = rng.randint(0, 255, (400, 400, 3), dtype=np.uint8)
lowres = rng.randint(80, 180, (64, 64, 3), dtype=np.uint8)

gray_val = rng.randint(80, 180, (400, 400), dtype=np.uint8)
grayscale = cv2.merge([gray_val, gray_val, gray_val])

# Blurry warm patch
blurry = cv2.GaussianBlur(np.full((400, 400, 3), (120, 140, 180), np.uint8), (31, 31), 10)

# Outdoor blue sky + green grass
outdoor = np.zeros((400, 400, 3), np.uint8)
outdoor[:200, :] = (230, 160, 60)   # blue sky (BGR)
outdoor[200:, :] = (50, 180, 50)    # green grass (BGR)

# White document screenshot with black text lines
doc_img = np.full((400, 400, 3), 255, np.uint8)
for y in range(40, 360, 28):
    cv2.putText(doc_img, "Medical Report Slide Text 12345", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# Synthetic orange retina fundus circle (for cross-modality test on SKIN tab)
fake_fundus = np.zeros((400, 400, 3), np.uint8)
cv2.circle(fake_fundus, (200, 200), 170, (25, 95, 205), -1)
cv2.circle(fake_fundus, (240, 200), 24, (45, 190, 240), -1)

# Full-frame skin patch (for cross-modality test on DR tab)
fake_skin = np.full((400, 400, 3), (150, 175, 215), np.uint8)
cv2.circle(fake_skin, (200, 200), 30, (60, 75, 110), -1)

attacks = [
    ("dr",   "All-black frame",               black),
    ("skin", "All-white glare frame",         white),
    ("dr",   "Random static noise",           noise),
    ("skin", "Low-res 64x64 photo",           lowres),
    ("skin", "Grayscale photo",               grayscale),
    ("skin", "Blurry blank patch",            blurry),
    ("skin", "Outdoor sky + grass scene",     outdoor),
    ("skin", "Text document / screenshot",    doc_img),
    ("skin", "Fundus retina on SKIN tab",     fake_fundus),
    ("dr",   "Skin patch on DR tab",          fake_skin),
]

passed = 0
print("\n=== RUNNING 10 HARDENING ATTACK TESTS ===")
for mode, name, img in attacks:
    res = post_image(mode, img)
    blocked = res.get("status") != "ok"
    reason = (res.get("quality", {}).get("errors") or [res.get("result", {}).get("error") or "PASSED"])[0]
    tag = "[PASS - BLOCKED]" if blocked else "[FAIL - SLIPPED THROUGH!]"
    print(f"  {tag:24s} | {mode.upper():4s} | {name:28s} -> {reason}")
    if blocked:
        passed += 1

print(f"\nSCORE: {passed}/{len(attacks)} attack scenarios blocked.")