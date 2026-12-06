"""Evaluation logic shared by evaluate.py and sweep_threshold.py."""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .boxes import iou_matrix
from .labels import is_numeric
from .recognize import crop
from .select import normalize_request

ROOT = Path(__file__).resolve().parents[2]
ANN_FILE = ROOT / "data" / "processed" / "annotations.json"


def load_split(split: str) -> list[tuple[Path, dict]]:
    if not ANN_FILE.exists():
        raise SystemExit("data/processed/annotations.json missing: run scripts/prepare_data.py")
    ann = json.loads(ANN_FILE.read_text())
    img_dir = ANN_FILE.parent / split / "images"
    return [(img_dir / name, a) for name, a in sorted(ann.items()) if a["split"] == split]


def gt_label(b: dict) -> str | None:
    """The label a GT button should be recognized as (None = out of scope)."""
    if b["direction"]:
        return b["direction"]
    if is_numeric(b["text"]):
        return normalize_request(b["text"])
    return None


def match(gt_boxes, pred_boxes, thr=0.5) -> dict[int, int]:
    """Greedy one-to-one matching by IoU. Returns {gt_idx: pred_idx}."""
    if not gt_boxes or not pred_boxes:
        return {}
    M = iou_matrix(gt_boxes, pred_boxes)
    out, used = {}, set()
    for g, p in sorted(np.argwhere(M >= thr), key=lambda gp: -M[gp[0], gp[1]]):
        if g in out or p in used:
            continue
        out[int(g)] = int(p)
        used.add(int(p))
    return out


def run_pipeline_on_split(pipe, items, batch=16):
    """Run detector in batches then the post-processing per image.
    Returns list of (image, ann, result)."""
    out = []
    for i in tqdm(range(0, len(items), batch), desc="pipeline"):
        chunk = items[i:i + batch]
        imgs = [cv2.imread(str(p)) for p, _ in chunk]
        t0 = time.perf_counter()
        dets = pipe.detector.predict_batch(imgs)
        det_ms = (time.perf_counter() - t0) * 1e3 / len(chunk)
        for (p, a), im, d in zip(chunk, imgs, dets):
            r = pipe.run(im, detections=d)
            r["timing_ms"]["detect"] = det_ms
            r["timing_ms"]["total"] = det_ms + r["timing_ms"]["recognize"]
            out.append((p, a, r))
    return out


def recognition_on_gt_crops(recognizer, items):
    """OCR on ground-truth boxes of numeric buttons: isolates OCR errors from
    detection errors."""
    rows = []
    for p, a in tqdm(items, desc="OCR on GT crops"):
        im = cv2.imread(str(p))
        gts = [b for b in a["buttons"] if is_numeric(b["text"])]
        reads = recognizer.read([crop(im, b["box"], recognizer.crop_pad) for b in gts])
        for b, (t, c) in zip(gts, reads):
            rows.append({"image": p.name, "gt": normalize_request(b["text"]),
                         "pred": normalize_request(t) if t else "", "conf": c})
    return rows


def recognition_on_detections(results):
    """Per GT button (numeric or up/down): was it detected (IoU>=0.5) and, if
    so, was it labelled correctly by the full pipeline?"""
    rows = []
    for p, a, r in results:
        gts = [(b, gt_label(b)) for b in a["buttons"]]
        gts = [(b, l) for b, l in gts if l is not None]
        m = match([b["box"] for b, _ in gts], [q["box"] for q in r["buttons"]])
        for gi, (b, lab) in enumerate(gts):
            pi = m.get(gi)
            pred = r["buttons"][pi] if pi is not None else None
            rows.append({
                "image": p.name, "gt": lab, "kind": "hall" if lab in ("up", "down") else "floor",
                "detected": pi is not None,
                "pred": normalize_request(pred["label"]) if pred and pred["label"] else "",
                "score": pred["score"] if pred else 0.0,
            })
    return rows


def request_kind(req: str) -> str:
    return "hall" if req in ("up", "down") else "floor"


def selection_requests(results, n_absent=1, seed=0):
    """Build requests per image and record the best candidate for each.

    present requests: every distinct in-scope GT label in the image
    absent requests : n_absent floor numbers NOT in the image, plus "up" or
                      "down" for images with no hallway buttons (the correct
                      answer is to reject)
    The threshold is applied afterwards, so one run serves every threshold.
    """
    rng = random.Random(seed)
    rows = []
    for p, a, r in results:
        gt_by_label: dict[str, list] = {}
        for b in a["buttons"]:
            lab = gt_label(b)
            if lab is not None:
                gt_by_label.setdefault(lab, []).append(b["box"])
        present = sorted(gt_by_label)
        all_text = {normalize_request(b["text"]) for b in a["buttons"] if is_numeric(b["text"])}
        pool = [str(i) for i in range(-3, 60) if str(i) not in all_text]
        absent = rng.sample(pool, n_absent)
        if not any(b["direction"] for b in a["buttons"]):
            absent.append(rng.choice(["up", "down"]))
        for req, kind in [(x, "present") for x in present] + [(x, "absent") for x in absent]:
            want = request_kind(req)
            cands = [q for q in r["buttons"] if q["kind"] == want and q["label"]
                     and normalize_request(q["label"]) == req]
            best = max(cands, key=lambda q: q["score"]) if cands else None
            correct = False
            if best is not None and req in gt_by_label:
                correct = max(iou_matrix([best["box"]], gt_by_label[req])[0]) >= 0.5
            rows.append({"image": p.name, "request": req, "kind": want, "type": kind,
                         "has_candidate": best is not None,
                         "score": best["score"] if best else 0.0, "correct": bool(correct)})
    return rows


def selection_at(rows, thr):
    """thr: a float, or {"floor": t1, "hall": t2} (one threshold per request kind)."""
    t_of = (lambda r: thr[r["kind"]]) if isinstance(thr, dict) else (lambda r: thr)
    n = len(rows)
    sel = [r for r in rows if r["has_candidate"] and r["score"] >= t_of(r)]
    correct = sum(r["correct"] for r in sel)
    wrong = len(sel) - correct
    answerable = sum(r["type"] == "present" for r in rows)
    return {"threshold": thr, "requests": n, "correct": correct, "wrong": wrong,
            "rejected": n - len(sel),
            "wrong_rate": wrong / n if n else 0.0,
            "wrong_rate_of_selections": wrong / len(sel) if sel else 0.0,
            "coverage": correct / answerable if answerable else 0.0}


def sweep(rows, thresholds=None):
    thresholds = thresholds if thresholds is not None else np.round(np.linspace(0, 0.99, 100), 2)
    return [selection_at(rows, float(t)) for t in thresholds]


def choose_threshold(rows, max_wrong):
    """Lowest threshold with wrong-selection rate <= max_wrong (most coverage
    that meets the safety target); the strictest one if none meets it."""
    sw = sweep(rows)
    ok = [s for s in sw if s["wrong_rate"] <= max_wrong]
    return min(ok, key=lambda s: s["threshold"]) if ok else max(sw, key=lambda s: s["threshold"])


def digit_confusion(rows):
    """Confusion counts for single-digit GT labels (rows from GT-crop OCR)."""
    labels = [str(i) for i in range(10)]
    cols = labels + ["other", "none"]
    M = np.zeros((10, len(cols)), int)
    for r in rows:
        if r["gt"] in labels:
            p = r["pred"]
            j = cols.index(p) if p in labels else (cols.index("none") if p == "" else cols.index("other"))
            M[int(r["gt"]), j] += 1
    return labels, cols, M


def top_confusions(rows, k=15):
    c = Counter((r["gt"], r["pred"] or "(none)") for r in rows if r["gt"] != r["pred"])
    return c.most_common(k)
