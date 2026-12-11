import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from feedback import get_feedback_stats, init_feedback_db, submit_feedback
from gradcam import GradCAMEngine
from inference import ScreeningEngine
from pdf_report import build_referral_pdf
from quality_gate import check_image_quality
from wrong_input_guard import WrongInputGuard

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_HTML = BACKEND_DIR.parent / "frontend" / "index.html"
DB_PATH = BACKEND_DIR / "pixelpulse.db"
UPLOAD_DIR = BACKEND_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

engine: Optional[ScreeningEngine] = None
gradcam_engine: Optional[GradCAMEngine] = None
wrong_input_guard: Optional[WrongInputGuard] = None


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_name TEXT,
                patient_age INTEGER,
                scan_type TEXT NOT NULL,
                triage TEXT NOT NULL,
                primary_score REAL NOT NULL,
                summary_label TEXT NOT NULL,
                inference_ms REAL NOT NULL,
                result_json TEXT NOT NULL,
                synced INTEGER DEFAULT 0,
                orig_img_path TEXT,
                heatmap_img_path TEXT
            )
            """
        )
        for col in ("orig_img_path", "heatmap_img_path"):
            try:
                conn.execute(f"ALTER TABLE screenings ADD COLUMN {col} TEXT")
            except sqlite3.OperationalError:
                pass
        conn.commit()


def save_screening(
    patient_name: str,
    patient_age: Optional[int],
    result: dict,
    orig_img_path: Optional[str],
    heatmap_img_path: Optional[str],
) -> tuple[int, str]:
    created_at = datetime.now().isoformat(timespec="seconds")
    score = result["severity_score"] if result["scan_type"] == "dr" else result["risky_probability"]
    summary = result["grade_label_en"] if result["scan_type"] == "dr" else result["top_class_label_en"]
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO screenings
                (created_at, patient_name, patient_age, scan_type, triage, primary_score,
                 summary_label, inference_ms, result_json, orig_img_path, heatmap_img_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                patient_name or "Anonymous",
                patient_age,
                result["scan_type"],
                result["triage"],
                float(score),
                summary,
                float(result["inference_ms"]),
                json.dumps(result, ensure_ascii=False),
                orig_img_path,
                heatmap_img_path,
            ),
        )
        conn.commit()
        return int(cur.lastrowid), created_at


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, gradcam_engine, wrong_input_guard
    init_db()
    init_feedback_db()
    engine = ScreeningEngine()
    try:
        wrong_input_guard = WrongInputGuard()
        print("Wrong-input Gatekeeper loaded (cached offline in models/gate/).")
    except Exception as e:
        wrong_input_guard = None
        print(f"Wrong-input Gatekeeper disabled ({e}).")
    try:
        gradcam_engine = GradCAMEngine()
        print("Pixel Pulse ONNX + Grad-CAM engines loaded successfully (100% offline).")
    except Exception as e:
        gradcam_engine = None
        print(f"ONNX loaded; Grad-CAM disabled ({e}).")
    yield


app = FastAPI(title="Pixel Pulse Offline Screening API", version="1.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_upload(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    return img


@app.get("/")
def serve_trial_ui():
    return FileResponse(FRONTEND_HTML)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "offline_ready": engine is not None,
        "gradcam_ready": gradcam_engine is not None,
        "gatekeeper_ready": wrong_input_guard is not None,
        "dr_cutoff": engine.dr_cutoff if engine else None,
        "skin_cutoff": round(engine.skin_cutoff, 5) if engine else None,
    }


@app.post("/screen/{mode}")
async def screen_image(
    mode: str,
    file: UploadFile = File(...),
    patient_name: str = Form("Anonymous"),
    patient_age: Optional[int] = Form(None),
    bypass_quality_gate: bool = Form(False),
):
    if mode not in ("dr", "skin"):
        raise HTTPException(status_code=400, detail="Mode must be 'dr' or 'skin'.")

    img_bgr = _decode_upload(await file.read())
    quality = check_image_quality(img_bgr, mode=mode)

    if wrong_input_guard is not None:
        guard = wrong_input_guard.check(img_bgr, mode=mode, quality_metrics=quality["metrics"])
        quality["metrics"].update(guard["metrics"])
        if not guard["passed"]:
            quality["passed"] = False
            quality["errors"].extend(guard["errors"])

    if not quality["passed"] and not bypass_quality_gate:
        return {
            "status": "rejected_quality",
            "scan_type": mode,
            "quality": quality,
            "result": None,
        }

    result = engine.predict_dr(img_bgr) if mode == "dr" else engine.predict_skin(img_bgr)

    if not result.get("valid_prediction", False):
        return {
            "status": "rejected_model_anomaly",
            "scan_type": mode,
            "quality": quality,
            "result": result,
        }

    # Generate Grad-CAM heatmap + Border-Focus Self-Check
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    orig_path = UPLOAD_DIR / f"{ts}_{mode}_orig.png"
    heat_path = UPLOAD_DIR / f"{ts}_{mode}_gradcam.png"
    heatmap_b64 = None
    orig_b64 = None

    if gradcam_engine is not None:
        try:
            if mode == "dr":
                aligned_orig, overlay, cam_info = gradcam_engine.generate_dr(img_bgr)
            else:
                focus_risky = result["triage"] in ("REFER", "REFER_URGENT")
                aligned_orig, overlay, cam_info = gradcam_engine.generate_skin(img_bgr, focus_risky=focus_risky)

            quality["metrics"]["gradcam_border_focus_pct"] = cam_info["border_focus_pct"]

            # Self-check: catch when Skin AI locks onto a finger/shadow at the frame edge
            if mode == "skin" and cam_info["border_distracted"]:
                result.setdefault("notes", []).insert(
                    0,
                    f"RETAKE RECOMMENDED: AI attention locked onto the outer border "
                    f"({cam_info['border_focus_pct']:.0f}% edge focus — possible finger, shadow, or hair) "
                    "instead of a centred skin lesion. Retake with the spot centred and fingers out of frame.",
                )

            cv2.imwrite(str(orig_path), aligned_orig)
            cv2.imwrite(str(heat_path), overlay)
            orig_b64 = gradcam_engine.to_base64_png(aligned_orig)
            heatmap_b64 = gradcam_engine.to_base64_png(overlay)
        except Exception as e:
            result.setdefault("notes", []).append(f"Grad-CAM unavailable for this image ({e}).")
            cv2.imwrite(str(orig_path), img_bgr)
            heat_path = None
    else:
        cv2.imwrite(str(orig_path), img_bgr)
        heat_path = None

    result["_quality"] = quality

    record_id, created_at = save_screening(
        patient_name,
        patient_age,
        result,
        str(orig_path) if orig_path and orig_path.exists() else None,
        str(heat_path) if heat_path and heat_path.exists() else None,
    )

    return {
        "status": "ok",
        "record_id": record_id,
        "created_at": created_at,
        "patient_name": patient_name,
        "patient_age": patient_age,
        "quality": quality,
        "result": result,
        "original_base64": orig_b64,
        "heatmap_base64": heatmap_b64,
        "report_url": f"/report/{record_id}",
    }


@app.get("/report/{record_id}")
def download_report(record_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM screenings WHERE id = ?", (record_id,)).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Screening record not found.")

    pdf_bytes = build_referral_pdf(
        record_id=row["id"],
        created_at=row["created_at"],
        patient_name=row["patient_name"],
        patient_age=row["patient_age"],
        result=json.loads(row["result_json"]),
        orig_img_path=row["orig_img_path"],
        heatmap_img_path=row["heatmap_img_path"],
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="PixelPulse_Report_{record_id:04d}.pdf"'},
    )


@app.get("/history")
def get_history(limit: int = 30):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, patient_name, patient_age, scan_type, triage,
                   primary_score, summary_label, inference_ms, synced
            FROM screenings
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"count": len(rows), "records": [dict(r) for r in rows]}


@app.get("/feedback/stats")
def feedback_stats():
    return get_feedback_stats()


@app.post("/feedback/{record_id}")
def record_feedback(
    record_id: int,
    is_correct: bool = Form(...),
    true_label: Optional[str] = Form(None),
    reviewer_notes: str = Form(""),
):
    try:
        return submit_feedback(
            record_id=record_id,
            is_correct=is_correct,
            true_label=true_label,
            reviewer_notes=reviewer_notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

import live_trace
live_trace.attach(app)
