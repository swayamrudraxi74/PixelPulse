import csv
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "pixelpulse.db"
FEEDBACK_DIR = BACKEND_DIR / "feedback_data"

VALID_DR_LABELS = {"0", "1", "2", "3", "4"}
VALID_SKIN_LABELS = {"akiec", "bcc", "bkl", "df", "mel", "nv", "scc", "vasc"}
RETRAIN_MIN_SAMPLES = 20  # Recommended minimum verified corrections before batch retraining


def init_feedback_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id INTEGER NOT NULL UNIQUE,
                reviewed_at TEXT NOT NULL,
                scan_type TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                true_label TEXT NOT NULL,
                reviewer_notes TEXT,
                saved_image_path TEXT,
                used_in_retrain INTEGER DEFAULT 0,
                FOREIGN KEY (record_id) REFERENCES screenings(id)
            )
            """
        )
        conn.commit()


def _append_correction_csv(scan_type: str, image_filename: str, true_label: str, predicted_label: str, is_correct: bool, record_id: int):
    mode_dir = FEEDBACK_DIR / scan_type
    mode_dir.mkdir(parents=True, exist_ok=True)
    csv_path = mode_dir / "corrections.csv"
    write_header = not csv_path.exists()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["record_id", "reviewed_at", "image_file", "predicted_label", "true_label", "is_correct"])
        writer.writerow([
            record_id,
            datetime.now().isoformat(timespec="seconds"),
            image_filename,
            predicted_label,
            true_label,
            int(is_correct),
        ])


def submit_feedback(
    record_id: int,
    is_correct: bool,
    true_label: Optional[str] = None,
    reviewer_notes: str = "",
) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM screenings WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            raise ValueError(f"Screening record {record_id} not found.")

        import json
        res = json.loads(row["result_json"])
        scan_type = row["scan_type"]
        predicted_label = str(res["estimated_grade"]) if scan_type == "dr" else str(res["top_class"])

        # Determine and validate ground-truth label
        if is_correct:
            final_label = predicted_label
        else:
            if not true_label:
                valid = sorted(VALID_DR_LABELS if scan_type == "dr" else VALID_SKIN_LABELS)
                raise ValueError(f"When is_correct=false, you must provide true_label from: {valid}")
            final_label = str(true_label).strip().lower()
            valid_set = VALID_DR_LABELS if scan_type == "dr" else VALID_SKIN_LABELS
            if final_label not in valid_set:
                raise ValueError(f"Invalid true_label '{final_label}' for {scan_type}. Allowed: {sorted(valid_set)}")

        # Copy the image into the Active Learning vault so it's ready for fine-tuning
        saved_img_path = None
        orig_path = row["orig_img_path"]
        if orig_path and Path(orig_path).exists():
            img_dir = FEEDBACK_DIR / scan_type / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            img_name = f"rec_{record_id:04d}_true_{final_label}.png"
            dst = img_dir / img_name
            shutil.copy2(orig_path, dst)
            saved_img_path = str(dst)
            _append_correction_csv(scan_type, img_name, final_label, predicted_label, is_correct, record_id)

        reviewed_at = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """
            INSERT INTO feedback
                (record_id, reviewed_at, scan_type, predicted_label, is_correct, true_label, reviewer_notes, saved_image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(record_id) DO UPDATE SET
                reviewed_at=excluded.reviewed_at,
                is_correct=excluded.is_correct,
                true_label=excluded.true_label,
                reviewer_notes=excluded.reviewer_notes,
                saved_image_path=excluded.saved_image_path,
                used_in_retrain=0
            """,
            (record_id, reviewed_at, scan_type, predicted_label, int(is_correct), final_label, reviewer_notes, saved_img_path),
        )
        conn.commit()

    return {
        "status": "feedback_saved",
        "record_id": record_id,
        "scan_type": scan_type,
        "predicted_label": predicted_label,
        "is_correct": is_correct,
        "true_label": final_label,
        "added_to_retrain_queue": not is_correct,
        "saved_image_path": saved_img_path,
    }


def get_feedback_stats() -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM feedback ORDER BY id DESC").fetchall()

    stats = {}
    for mode in ("dr", "skin"):
        m_rows = [r for r in rows if r["scan_type"] == mode]
        total = len(m_rows)
        correct = sum(r["is_correct"] for r in m_rows)
        mistakes = total - correct
        pending_retrain = sum(1 for r in m_rows if r["used_in_retrain"] == 0)
        stats[mode] = {
            "total_reviewed": total,
            "correct": correct,
            "mistakes_logged": mistakes,
            "live_accuracy_pct": round(100.0 * correct / total, 1) if total else None,
            "pending_for_next_retrain": pending_retrain,
            "ready_for_retrain": pending_retrain >= RETRAIN_MIN_SAMPLES,
            "recommended_min_samples": RETRAIN_MIN_SAMPLES,
        }

    recent = [
        {
            "record_id": r["record_id"],
            "reviewed_at": r["reviewed_at"],
            "scan_type": r["scan_type"],
            "predicted_label": r["predicted_label"],
            "true_label": r["true_label"],
            "is_correct": bool(r["is_correct"]),
            "reviewer_notes": r["reviewer_notes"],
        }
        for r in rows[:20]
    ]

    return {"summary": stats, "recent_reviews": recent}