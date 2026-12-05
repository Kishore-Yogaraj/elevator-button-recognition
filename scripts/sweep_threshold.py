"""Pick the selection confidence threshold on the VALIDATION split and fix it
before testing (proposal: thresholds are chosen on val, then frozen).

Rule: the lowest threshold whose wrong-selection rate (wrong / all requests)
is <= --max-wrong (default 1%). Lower threshold = more coverage, so this is
the highest-coverage setting that meets the safety target.

Usage:
    python scripts/sweep_threshold.py
    python scripts/sweep_threshold.py --max-wrong 0.005
Writes configs/selection_threshold.yaml and results/val[_<recognizer>]/threshold_sweep.csv/.png
    python scripts/sweep_threshold.py --recognizer easyocr   # baseline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from elevator_vision import metrics as M  # noqa: E402
from elevator_vision.config import THRESHOLD_FILE, build_pipeline, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-wrong", type=float, default=0.01)
    ap.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--weights")
    ap.add_argument("--recognizer", choices=["crnn", "easyocr", "digit_cnn"],
                    help="override the recognizer in configs/pipeline.yaml")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config, weights=args.weights, recognizer=args.recognizer)
    pipe = build_pipeline(cfg)
    items = M.load_split("val")[: args.limit] if args.limit else M.load_split("val")
    results = M.run_pipeline_on_split(pipe, items)
    rows = M.selection_requests(results)
    sw = M.sweep(rows)

    ok = [s for s in sw if s["wrong_rate"] <= args.max_wrong]
    chosen = min(ok, key=lambda s: s["threshold"]) if ok else max(sw, key=lambda s: s["threshold"])
    rec = cfg["recognizer"]
    out = ROOT / "results" / ("val" if rec == "crnn" else f"val_{rec}")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sw).to_csv(out / "threshold_sweep.csv", index=False)

    from evaluate import plot_tradeoff
    plot_tradeoff(sw, chosen, out / "threshold_sweep.png")

    data = (yaml.safe_load(THRESHOLD_FILE.read_text()) or {}) if THRESHOLD_FILE.exists() else {}
    data[rec] = {"threshold": chosen["threshold"], "max_wrong_rate_target": args.max_wrong,
                 "val_wrong_rate": round(chosen["wrong_rate"], 4),
                 "val_coverage": round(chosen["coverage"], 4)}
    THRESHOLD_FILE.write_text(
        "# Written by scripts/sweep_threshold.py on the VALIDATION split (one entry per\n"
        "# recognizer). Fixed before testing; do not tune on test.\n"
        + yaml.safe_dump(data, sort_keys=False))
    print(f"[{rec}] chosen threshold {chosen['threshold']:.2f}: val coverage {chosen['coverage']:.1%}, "
          f"wrong-selection rate {chosen['wrong_rate']:.2%} -> {THRESHOLD_FILE}")


if __name__ == "__main__":
    main()
