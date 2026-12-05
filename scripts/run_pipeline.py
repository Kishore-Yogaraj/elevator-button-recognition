"""Run the pipeline on an image or a folder of images (any photos, including
your own), save annotated images + JSON.

Usage:
    python scripts/run_pipeline.py data/processed/test/images --limit 20
    python scripts/run_pipeline.py path/to/my_photo.jpg
    python scripts/run_pipeline.py path/to/folder --out results/demo --no-conf

Colors: blue = car (interior) panel, purple = hallway panel, green = floor
button with its number, orange = hallway Up/Down, grey = button not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elevator_vision.config import build_pipeline, load_config  # noqa: E402
from elevator_vision.viz import draw_result  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    ap.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--weights")
    ap.add_argument("--recognizer", choices=["crnn", "easyocr", "digit_cnn"],
                    help="override the recognizer in configs/pipeline.yaml")
    ap.add_argument("--device")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-conf", action="store_true", help="hide confidence numbers on the drawing")
    args = ap.parse_args()

    files = [args.source] if args.source.is_file() else sorted(
        p for p in args.source.iterdir() if p.suffix.lower() in EXTS)
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit(f"No images found at {args.source}")

    pipe = build_pipeline(load_config(args.config, weights=args.weights, device=args.device, recognizer=args.recognizer))
    args.out.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip unreadable {f}")
            continue
        r = pipe.run(img)
        all_results[f.name] = r
        cv2.imwrite(str(args.out / f"{f.stem}_pred.jpg"), draw_result(img, r, show_conf=not args.no_conf))
        floors = sorted({b["label"] for b in r["buttons"] if b["kind"] == "floor" and b["label"]},
                        key=lambda s: int(s))
        halls = [b["label"] for b in r["buttons"] if b["kind"] == "hall" and b["label"]]
        print(f"{f.name}: {len(r['panels'])} panel(s), {len(r['buttons'])} buttons, floors read {floors}"
              + (f", hallway {halls}" if halls else "") + f"  [{r['timing_ms']['total']:.0f} ms]")
    (args.out / "predictions.json").write_text(json.dumps(all_results, indent=1))
    print(f"Saved annotated images and predictions.json to {args.out}")


if __name__ == "__main__":
    main()
