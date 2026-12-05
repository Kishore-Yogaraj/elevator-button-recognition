"""Convert the raw Roboflow export into this project's format.

Input  : data/raw/<export>/{train,valid,test}/{images,labels} + data.yaml
         (one YOLO class per button *text*, 368 classes)
Output : data/processed/{train,val,test}/{images,labels}  YOLO labels with
         3 detector classes: button, car_panel, hall_panel
         data/processed/annotations.json  per-image ground truth with button
         text, Up/Down direction and panel membership (used for OCR,
         hallway and selection evaluation)
         configs/data.yaml  generated for Ultralytics

Panel boxes are not in the source data. They are derived by clustering the
button boxes of an image (buttons closer than ~2 button-sizes are one panel)
and taking the union box plus a margin. A panel is a hall_panel if its buttons
are Up/Down buttons (with at most one other button), otherwise a car_panel.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw path/to/other/roboflow_export
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elevator_vision import labels as L  # noqa: E402
from elevator_vision.boxes import (  # noqa: E402
    cluster_boxes, union_box, xyxy_to_yolo, yolo_to_xyxy,
)

SPLITS = {"train": "train", "valid": "val", "test": "test"}
DEFAULT_RAW = ROOT / "data" / "raw" / "elevator_buttons"


def merge_stacked_hall_groups(groups, buttons):
    """Up and Down call buttons are sometimes separated by a keyhole or sign,
    which splits them into two clusters. Merge hallway-only clusters that are
    horizontally aligned (one above the other) into a single hall panel."""
    def is_hall(g):
        return L.is_hallway_image([buttons[i]["text"] for i in g])

    def xrange(g):
        return min(buttons[i]["box"][0] for i in g), max(buttons[i]["box"][2] for i in g)

    groups = [list(g) for g in groups]
    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                if not (is_hall(ga) and is_hall(gb)):
                    continue
                (a1, a2), (b1, b2) = xrange(ga), xrange(gb)
                overlap = min(a2, b2) - max(a1, b1)
                if overlap > 0.5 * min(a2 - a1, b2 - b1) and is_hall(ga + gb):
                    groups[a] = ga + gb
                    del groups[b]
                    merged = True
                    break
            if merged:
                break
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="folder containing data.yaml of the Roboflow export")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--gap-factor", type=float, default=2.0, help="panel clustering distance in button sizes")
    ap.add_argument("--panel-margin", type=float, default=0.5, help="panel box margin in button sizes")
    args = ap.parse_args()

    src_yaml = args.raw / "data.yaml"
    if not src_yaml.exists():
        sys.exit(f"Cannot find {src_yaml}. Run scripts/download_data.py first (see README).")
    names = yaml.safe_load(src_yaml.read_text())["names"]

    if args.out.exists():
        shutil.rmtree(args.out)
    annotations = {}
    stats = Counter()

    for src_split, split in SPLITS.items():
        img_dir = args.raw / src_split / "images"
        lbl_dir = args.raw / src_split / "labels"
        out_img = args.out / split / "images"
        out_lbl = args.out / split / "labels"
        out_img.mkdir(parents=True)
        out_lbl.mkdir(parents=True)

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            with Image.open(img_path) as im:
                w, h = im.size
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            buttons = []
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    text = names[int(parts[0])]
                    if not L.is_button(text):
                        stats["dropped_non_button"] += 1
                        continue
                    box = yolo_to_xyxy(*map(float, parts[1:]), w, h)
                    buttons.append({"box": [round(v, 2) for v in box], "text": text,
                                    "direction": L.direction_of(text)})

            panels = []
            groups = merge_stacked_hall_groups(
                cluster_boxes([b["box"] for b in buttons], args.gap_factor), buttons)
            for pid, idx in enumerate(groups):
                texts = [buttons[i]["text"] for i in idx]
                ptype = "hall_panel" if L.is_hallway_image(texts) else "car_panel"
                pbox = union_box([buttons[i]["box"] for i in idx], args.panel_margin, w, h)
                panels.append({"box": [round(v, 2) for v in pbox], "type": ptype})
                for i in idx:
                    buttons[i]["panel"] = pid
                stats[ptype] += 1

            yolo_lines = []
            for b in buttons:
                yolo_lines.append((L.BUTTON, xyxy_to_yolo(*b["box"], w, h)))
            for p in panels:
                cls = L.HALL_PANEL if p["type"] == "hall_panel" else L.CAR_PANEL
                yolo_lines.append((cls, xyxy_to_yolo(*p["box"], w, h)))
            (out_lbl / (img_path.stem + ".txt")).write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n" for c, (x, y, bw, bh) in yolo_lines))
            shutil.copy2(img_path, out_img / img_path.name)

            annotations[img_path.name] = {"split": split, "width": w, "height": h,
                                          "buttons": buttons, "panels": panels}
            stats[f"{split}_images"] += 1
            stats["buttons"] += len(buttons)
            stats["numeric_buttons"] += sum(L.is_numeric(b["text"]) for b in buttons)

    (args.out / "annotations.json").write_text(json.dumps(annotations))

    data_yaml = {
        "path": str(args.out.resolve()).replace("\\", "/"),
        "train": "train/images", "val": "val/images", "test": "test/images",
        "names": {i: n for i, n in enumerate(L.DETECTOR_CLASSES)},
    }
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "data.yaml").write_text(
        "# Generated by scripts/prepare_data.py -- re-run it after moving the repo.\n"
        + yaml.safe_dump(data_yaml, sort_keys=False))

    print("Done. Summary:")
    for k, v in sorted(stats.items()):
        print(f"  {k:22s} {v}")
    print(f"Wrote {args.out} and configs/data.yaml")


if __name__ == "__main__":
    main()
