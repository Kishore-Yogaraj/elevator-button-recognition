"""Evaluate the full pipeline on a split and write every metric in the
proposal to results/<split>/.

Usage:
    python scripts/evaluate.py                 # test split, configs/pipeline.yaml
    python scripts/evaluate.py --split val
    python scripts/evaluate.py --device cpu    # inference timing on CPU
    python scripts/evaluate.py --recognizer easyocr   # off-the-shelf OCR baseline
                                               # -> results/test_easyocr/

Outputs (results/<split>/):
    detection_metrics.csv     P, R, mAP@0.5, mAP@0.5:0.95 per class (Ultralytics val)
    recognition_gt_crops.csv  OCR on ground-truth boxes (isolates OCR errors)
    recognition_detected.csv  full pipeline per GT button (detection + recognition)
    selection_requests.csv    every request with best candidate score / correctness
    selection_sweep.csv       wrong-selection rate vs coverage for all thresholds
    digit_confusion.png/.csv  single-digit confusion matrix
    selection_tradeoff.png    wrong-selection rate vs coverage curve
    summary.json / summary.md headline numbers
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elevator_vision import metrics as M  # noqa: E402
from elevator_vision.config import build_pipeline, load_config, load_threshold  # noqa: E402


def detection_metrics(weights, split, imgsz, device, out_dir):
    from ultralytics import YOLO

    model = YOLO(weights)
    v = model.val(data=str(ROOT / "configs" / "data.yaml"), split=split, imgsz=imgsz,
                  device=device, batch=8, plots=True, verbose=False,
                  project=str(out_dir), name="ultralytics_val", exist_ok=True)
    rows = []
    names = v.names
    for i, c in enumerate(v.ap_class_index):
        p, r, ap50, ap = v.box.class_result(i)
        rows.append({"class": names[int(c)], "precision": p, "recall": r, "mAP50": ap50, "mAP50-95": ap})
    rows.append({"class": "all", "precision": v.box.mp, "recall": v.box.mr,
                 "mAP50": v.box.map50, "mAP50-95": v.box.map})
    return pd.DataFrame(rows)


def plot_confusion(labels, cols, Mx, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    norm = Mx / np.maximum(1, Mx.sum(1, keepdims=True))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title("Single-digit recognition on GT crops (row-normalized)")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            if Mx[i, j]:
                ax.text(j, i, Mx[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tradeoff(sweeps, chosen, path):
    """sweeps / chosen: dicts keyed by request kind ("floor", "hall")."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for kind, color in (("floor", "tab:blue"), ("hall", "tab:orange")):
        if kind not in sweeps:
            continue
        sw = sweeps[kind]
        ax.plot([s["coverage"] for s in sw], [s["wrong_rate"] for s in sw], marker=".", ms=3,
                color=color, label=f"{kind} requests")
        c = chosen.get(kind) if chosen else None
        if c is not None:
            ax.scatter([c["coverage"]], [c["wrong_rate"]], color=color, edgecolor="red", s=60, zorder=3,
                       label=f'{kind}: threshold {c["threshold"]:.2f}')
    ax.legend()
    ax.set_xlabel("coverage (correct selections / answerable requests)")
    ax.set_ylabel("wrong-selection rate (wrong / all requests)")
    ax.set_title("Selection trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--weights")
    ap.add_argument("--recognizer", choices=["crnn", "easyocr", "digit_cnn"],
                    help="override the recognizer in configs/pipeline.yaml")
    ap.add_argument("--device")
    ap.add_argument("--limit", type=int, help="only the first N images (quick check)")
    ap.add_argument("--skip-detection-metrics", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, weights=args.weights, device=args.device, recognizer=args.recognizer)
    out_dir = ROOT / "results" / (args.split if cfg["recognizer"] == "crnn" else f"{args.split}_{cfg['recognizer']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"split": args.split, "weights": Path(cfg["weights"]).name, "recognizer": cfg["recognizer"]}

    # 1) detection metrics -------------------------------------------------
    if not args.skip_detection_metrics:
        det = detection_metrics(cfg["weights"], args.split, cfg["imgsz"], cfg.get("device"), out_dir)
        det.to_csv(out_dir / "detection_metrics.csv", index=False)
        print(det.to_string(index=False))
        summary["detection"] = det.set_index("class").round(4).to_dict(orient="index")

    pipe = build_pipeline(cfg)
    items = M.load_split(args.split)
    if args.limit:
        items = items[: args.limit]

    # 2) recognition on GT crops --------------------------------------------
    gt_rows = M.recognition_on_gt_crops(pipe.recognizer, items)
    gt_df = pd.DataFrame(gt_rows)
    gt_df.to_csv(out_dir / "recognition_gt_crops.csv", index=False)
    summary["recognition_gt_crops_accuracy"] = float((gt_df["gt"] == gt_df["pred"]).mean())
    summary["recognition_gt_crops_n"] = len(gt_df)
    labels, cols, Mx = M.digit_confusion(gt_rows)
    pd.DataFrame(Mx, index=labels, columns=cols).to_csv(out_dir / "digit_confusion.csv")
    plot_confusion(labels, cols, Mx, out_dir / "digit_confusion.png")
    summary["top_confusions_gt_crops"] = [f"{g}->{p}: {n}" for (g, p), n in M.top_confusions(gt_rows)]

    # 3) full pipeline on detections -----------------------------------------
    results = M.run_pipeline_on_split(pipe, items)
    det_rows = pd.DataFrame(M.recognition_on_detections(results))
    det_rows.to_csv(out_dir / "recognition_detected.csv", index=False)
    for kind in ("floor", "hall"):
        d = det_rows[det_rows["kind"] == kind]
        if len(d):
            summary[f"{kind}_buttons"] = {
                "n_gt": len(d),
                "detection_recall": float(d["detected"].mean()),
                "label_accuracy_all_gt": float((d["gt"] == d["pred"]).mean()),
                "label_accuracy_on_detected": float((d[d["detected"]]["gt"] == d[d["detected"]]["pred"]).mean()),
            }

    # 4) selection -----------------------------------------------------------
    sel_rows = M.selection_requests(results)
    pd.DataFrame(sel_rows).to_csv(out_dir / "selection_requests.csv", index=False)
    thr = load_threshold(cfg["recognizer"])
    sweeps, chosen = {}, {}
    for kind in ("floor", "hall"):
        kr = [r for r in sel_rows if r["kind"] == kind]
        sweeps[kind] = M.sweep(kr)
        chosen[kind] = M.selection_at(kr, thr[kind])
    pd.concat([pd.DataFrame(sweeps[k]).assign(kind=k) for k in sweeps]).to_csv(
        out_dir / "selection_sweep.csv", index=False)
    summary["selection_at_threshold"] = {"all": M.selection_at(sel_rows, thr), **chosen}
    plot_tradeoff(sweeps, chosen, out_dir / "selection_tradeoff.png")

    # 5) timing --------------------------------------------------------------
    t = pd.DataFrame([r["timing_ms"] for _, _, r in results])
    import torch
    summary["timing_ms_per_image"] = {k: round(float(v), 1) for k, v in t.mean().items()}
    summary["hardware"] = (torch.cuda.get_device_name(0)
                           if torch.cuda.is_available() and str(cfg.get("device")) != "cpu" else "CPU")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary, out_dir / "summary.md")
    print((out_dir / "summary.md").read_text())


def write_markdown(s, path):
    L = [f"# Results: {s['split']} split, recognizer = {s['recognizer']}", ""]
    if "detection" in s:
        L += ["## Detection", "", "| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|---|"]
        for c, d in s["detection"].items():
            L.append(f"| {c} | {d['precision']:.3f} | {d['recall']:.3f} | {d['mAP50']:.3f} | {d['mAP50-95']:.3f} |")
        L.append("")
    L += ["## Recognition", "",
          f"- Full-number accuracy on **ground-truth** crops: **{s['recognition_gt_crops_accuracy']:.1%}** "
          f"({s['recognition_gt_crops_n']} numeric buttons)"]
    for kind in ("floor", "hall"):
        if f"{kind}_buttons" in s:
            d = s[f"{kind}_buttons"]
            L.append(f"- {kind} buttons (n={d['n_gt']}): detection recall {d['detection_recall']:.1%}, "
                     f"correct label on detected {d['label_accuracy_on_detected']:.1%}, "
                     f"end-to-end {d['label_accuracy_all_gt']:.1%}")
    L += ["", "Most common OCR confusions (gt->pred): " + ", ".join(s["top_confusions_gt_crops"][:10]), ""]
    sel = s["selection_at_threshold"]
    L += ["## Requested-button selection", "",
          "Requests per image: every in-scope label present (floor numbers, Up, Down), plus one floor "
          "number that is absent, plus Up or Down on images without hallway buttons (correct answer: reject). "
          "Thresholds were picked on val and fixed.", "",
          "| requests | threshold | n | correct | wrong | rejected | wrong rate | coverage |",
          "|---|---|---|---|---|---|---|---|"]
    for k in ("floor", "hall", "all"):
        c = sel[k]
        t = c["threshold"]
        t = f"{t['floor']:.2f} / {t['hall']:.2f}" if isinstance(t, dict) else f"{t:.2f}"
        L.append(f"| {k} | {t} | {c['requests']} | {c['correct']} | {c['wrong']} | {c['rejected']} | "
                 f"{c['wrong_rate']:.2%} | {c['coverage']:.1%} |")
    L.append("")
    t = s["timing_ms_per_image"]
    L += ["## Inference time", "", f"{s['hardware']}: detect {t['detect']:.1f} ms, "
          f"recognize {t['recognize']:.1f} ms, total {t['total']:.1f} ms per image"]
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
