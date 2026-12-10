"""
Offline Continual Fine-Tuning Script (Human-in-the-Loop Active Learning)
Usage (from backend folder with venv active):
    python retrain_from_feedback.py --mode skin --epochs 5
    python retrain_from_feedback.py --mode dr --epochs 5
"""
import argparse
import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR.parent / "models"
FEEDBACK_DIR = BACKEND_DIR / "feedback_data"
DB_PATH = BACKEND_DIR / "pixelpulse.db"


def load_preprocess_fundus():
    spec = importlib.util.spec_from_file_location("preprocess_fundus", MODELS_DIR / "dr" / "preprocess_fundus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.preprocess_fundus


class FeedbackDataset(Dataset):
    def __init__(self, rows, img_dir: Path, mode: str, meta: dict):
        self.rows = rows
        self.img_dir = img_dir
        self.mode = mode
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.size = int(meta["image_size"])
        self.classes = meta.get("classes", [])
        self.preprocess_fundus = load_preprocess_fundus() if mode == "dr" else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        bgr = cv2.imread(str(self.img_dir / row["image_file"]))
        if self.mode == "dr":
            p = self.preprocess_fundus(bgr)
            rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            y = np.float32(float(row["true_label"]))
        else:
            h, w = bgr.shape[:2]
            s = min(h, w)
            y0, x0 = (h - s) // 2, (w - s) // 2
            crop = cv2.resize(bgr[y0:y0 + s, x0:x0 + s], (self.size, self.size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            y = int(self.classes.index(row["true_label"]))

        # Simple flip augmentation
        if np.random.rand() < 0.5:
            rgb = rgb[:, ::-1, :].copy()

        x = ((rgb - self.mean) / self.std).transpose(2, 0, 1)
        weight = 2.0 if row["is_correct"] == "0" else 1.0  # Upweight mistakes 2x
        return torch.from_numpy(x.astype(np.float32)), y, np.float32(weight)


def freeze_early_layers(model: nn.Module):
    """Freeze early feature extractor to prevent catastrophic forgetting on small feedback batches."""
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if any(k in name for k in ("blocks.5", "blocks.6", "conv_head", "bn2", "classifier")):
            p.requires_grad = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dr", "skin"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--force", action="store_true", help="Run even if fewer than 10 samples exist")
    args = parser.parse_args()

    mode_fb = FEEDBACK_DIR / args.mode
    csv_path = mode_fb / "corrections.csv"
    if not csv_path.exists():
        print(f"No feedback CSV found at {csv_path}. Review some cases first via POST /feedback/{{record_id}}.")
        return

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Keep latest review per record_id
    latest = {r["record_id"]: r for r in rows}
    rows = list(latest.values())
    print(f"Loaded {len(rows)} reviewed {args.mode.upper()} cases ({sum(r['is_correct']=='0' for r in rows)} mistakes).")

    if len(rows) < 10 and not args.force:
        print("Safety stop: fewer than 10 reviewed cases. Collect more feedback (or pass --force to test the script).")
        return

    model_dir = MODELS_DIR / args.mode
    meta = json.loads((model_dir / f"{args.mode}_meta.json").read_text())
    num_classes = 1 if args.mode == "dr" else len(meta["classes"])
    base_pt = model_dir / f"{args.mode}_b0.pt"

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(base_pt, map_location="cpu", weights_only=True))
    freeze_early_layers(model)

    ds = FeedbackDataset(rows, mode_fb / "images", args.mode, meta)
    dl = DataLoader(ds, batch_size=min(8, len(ds)), shuffle=True)

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(reduction="none") if args.mode == "dr" else nn.CrossEntropyLoss(reduction="none")

    model.train()
    for ep in range(1, args.epochs + 1):
        total = 0.0
        for x, y, w in dl:
            opt.zero_grad()
            out = model(x).squeeze(1) if args.mode == "dr" else model(x)
            per_sample = loss_fn(out, y)
            loss = (per_sample * w).mean()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {ep}/{args.epochs} | weighted feedback loss: {total / len(dl):.4f}")

    # Save candidate files (never overwrite validated v1 automatically!)
    cand_dir = BACKEND_DIR / "candidate_models"
    cand_dir.mkdir(exist_ok=True)
    cand_pt = cand_dir / f"{args.mode}_b0_v2_candidate.pt"
    cand_onnx = cand_dir / f"{args.mode}_b0_v2_candidate.onnx"

    model.eval()
    torch.save(model.state_dict(), cand_pt)
    dummy = torch.randn(1, 3, int(meta["image_size"]), int(meta["image_size"]))
    out_name = "severity" if args.mode == "dr" else "logits"
    torch.onnx.export(model, dummy, str(cand_onnx), input_names=["image"], output_names=[out_name])

    # Mark feedback records as consumed
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE feedback SET used_in_retrain = 1 WHERE scan_type = ?", (args.mode,))
        conn.commit()

    print(f"\nSaved candidate model -> {cand_pt}")
    print(f"Saved candidate ONNX  -> {cand_onnx}")
    print("IMPORTANT: Validate this candidate on your held-out test set before replacing the production v1 model!")


if __name__ == "__main__":
    main()