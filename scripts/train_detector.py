"""Fine-tune a COCO-pretrained YOLO model to detect buttons and panels.

Usage:
    python scripts/train_detector.py                      # settings from configs/train.yaml
    python scripts/train_detector.py --model yolo11n.pt --epochs 5 --name smoke   # quick check
    python scripts/train_detector.py --batch 4            # if CUDA runs out of memory
    python scripts/train_detector.py --time 1.25          # fixed 1.25 h budget (what we used)

Results go to runs/detect/<name>/ (curves, confusion matrix, weights/best.pt).
best.pt is also copied to weights/detector_best.pt, which the other scripts use
by default.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--model")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--time", type=float, help="training budget in hours (overrides epochs; "
                    "the LR schedule is fitted to the budget)")
    ap.add_argument("--device", help="0 for first GPU, cpu for CPU (default: auto)")
    ap.add_argument("--name", default="buttons")
    ap.add_argument("--no-copy", action="store_true", help="do not copy best.pt to weights/")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit("configs/data.yaml missing: run scripts/prepare_data.py first.")

    cfg = yaml.safe_load(args.config.read_text())
    for k in ("model", "epochs", "batch", "imgsz", "device", "time"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    model_name = cfg.pop("model")

    from ultralytics import YOLO

    model = YOLO(model_name)
    model.train(data=str(args.data), project=str(ROOT / "runs" / "detect"), name=args.name,
                exist_ok=True, **cfg)

    best = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    if best.exists() and not args.no_copy:
        (ROOT / "weights").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "weights" / "detector_best.pt")
        print(f"Copied {best} -> weights/detector_best.pt")


if __name__ == "__main__":
    main()
