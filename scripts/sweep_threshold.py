"""Pick the selection confidence thresholds on the VALIDATION split and fix
them before testing (proposal: thresholds are chosen on val, then frozen).

Two thresholds are picked, one for floor-number requests and one for Up/Down
requests, because the two scores are built differently.
Rule (for each): the lowest threshold whose wrong-selection rate
(wrong / all requests of that kind) is <= --max-wrong (default 1%). Lower
threshold = more coverage, so this is the highest-coverage setting that meets
the safety target.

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
    rec = cfg["recognizer"]
    out = ROOT / "results" / ("val" if rec == "crnn" else f"val_{rec}")
    out.mkdir(parents=True, exist_ok=True)

    from evaluate import plot_tradeoff

    entry, sweeps, chosen = {}, {}, {}
    for kind in ("floor", "hall"):
        kr = [r for r in rows if r["kind"] == kind]
        sweeps[kind] = M.sweep(kr)
        chosen[kind] = M.choose_threshold(kr, args.max_wrong)
        entry[kind] = {"threshold": chosen[kind]["threshold"], "val_requests": len(kr),
                       "val_wrong_rate": round(chosen[kind]["wrong_rate"], 4),
                       "val_coverage": round(chosen[kind]["coverage"], 4)}
        print(f"[{rec}] {kind:5s} threshold {chosen[kind]['threshold']:.2f}: val coverage "
              f"{chosen[kind]['coverage']:.1%}, wrong-selection rate {chosen[kind]['wrong_rate']:.2%}")
    pd.concat([pd.DataFrame(sweeps[k]).assign(kind=k) for k in sweeps]).to_csv(
        out / "threshold_sweep.csv", index=False)
    plot_tradeoff(sweeps, chosen, out / "threshold_sweep.png")

    entry["max_wrong_rate_target"] = args.max_wrong
    data = (yaml.safe_load(THRESHOLD_FILE.read_text()) or {}) if THRESHOLD_FILE.exists() else {}
    data[rec] = entry
    THRESHOLD_FILE.write_text(
        "# Written by scripts/sweep_threshold.py on the VALIDATION split: one floor and one\n"
        "# hallway threshold per recognizer. Fixed before testing; do not tune on test.\n"
        + yaml.safe_dump(data, sort_keys=False))
    print(f"-> {THRESHOLD_FILE}")


if __name__ == "__main__":
    main()
