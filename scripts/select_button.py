"""Ask for a floor (or Up/Down) in an image and get the button to press, or a
REJECT when the system is not confident enough.

Usage:
    python scripts/select_button.py IMAGE --floor 5
    python scripts/select_button.py IMAGE --floor up
    python scripts/select_button.py IMAGE --floor 12 --threshold 0.3

Saves IMAGE_select_<floor>.jpg (selected button outlined in red) to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elevator_vision.config import build_pipeline, load_config, load_threshold  # noqa: E402
from elevator_vision.select import select_button  # noqa: E402
from elevator_vision.viz import draw_result  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--floor", required=True, help='floor number, "up" or "down"')
    ap.add_argument("--threshold", type=float, help="override the val-selected threshold")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "select")
    ap.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--weights")
    ap.add_argument("--recognizer", choices=["crnn", "easyocr", "digit_cnn"],
                    help="override the recognizer in configs/pipeline.yaml")
    args = ap.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        sys.exit(f"Cannot read {args.image}")
    thr = args.threshold if args.threshold is not None else None
    cfg = load_config(args.config, weights=args.weights, recognizer=args.recognizer)
    thr = thr if thr is not None else load_threshold(cfg["recognizer"])
    pipe = build_pipeline(cfg)
    r = pipe.run(img)
    sel = select_button(r, args.floor, thr)

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.image.stem}_select_{args.floor}.jpg"
    cv2.imwrite(str(out), draw_result(img, r, selected=sel))
    if sel is None:
        print(json.dumps({"request": args.floor, "decision": "REJECT", "threshold": thr}))
    else:
        print(json.dumps({"request": args.floor, "decision": "SELECT",
                          "box_xyxy": [round(v, 1) for v in sel["box"]],
                          "label": sel["label"], "score": round(sel["score"], 3), "threshold": thr}))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
