"""Train the CRNN floor-number recognizer on button crops.

Training samples are the ground-truth button boxes of the TRAIN split:
  * numeric buttons -> their number ("12", "-1")
  * every other button (open, close, B1, up, blurred, ...) -> empty string,
    so the model learns to output nothing for non-floor buttons.
Boxes are randomly jittered (shift/scale) so the model is robust to the
slightly-off boxes a detector produces. Validation = clean GT crops of VAL.

Usage:
    python scripts/train_recognizer.py                 # ~15-40 min on a laptop GPU
    python scripts/train_recognizer.py --epochs 10     # quicker
Writes weights/recognizer_crnn.pt and runs/recognizer/history.csv
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elevator_vision.crnn import CRNN, CRNNRecognizer, encode, greedy_decode, to_input  # noqa: E402
from elevator_vision.labels import is_numeric  # noqa: E402
from elevator_vision.recognize import crop  # noqa: E402

CTX = 0.3  # context stored around each box so jitter can move outside it


def load_samples(split):
    ann = json.loads((ROOT / "data" / "processed" / "annotations.json").read_text())
    out = []
    for name, a in sorted(ann.items()):
        if a["split"] != split:
            continue
        im = cv2.imread(str(ROOT / "data" / "processed" / split / "images" / name))
        H, W = im.shape[:2]
        for b in a["buttons"]:
            x1, y1, x2, y2 = b["box"]
            w, h = x2 - x1, y2 - y1
            if w < 3 or h < 3:
                continue
            X1, Y1 = int(max(0, x1 - CTX * w)), int(max(0, y1 - CTX * h))
            X2, Y2 = int(min(W, x2 + CTX * w)), int(min(H, y2 + CTX * h))
            text = str(int(b["text"])) if is_numeric(b["text"]) else ""
            out.append((im[Y1:Y2, X1:X2].copy(), (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1), text))
    return out


def augment(patch, box, rng):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    s = rng.uniform(0.9, 1.15)
    cx = (x1 + x2) / 2 + rng.gauss(0, 0.06 * w)
    cy = (y1 + y2) / 2 + rng.gauss(0, 0.06 * h)
    nb = (cx - s * w / 2, cy - s * h / 2, cx + s * w / 2, cy + s * h / 2)
    c = crop(patch, nb, CRNNRecognizer.crop_pad).astype(np.float32)
    c = c * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)  # contrast / brightness
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        c = cv2.GaussianBlur(c, (k, k), 0)
    if rng.random() < 0.3:
        c = c + np.random.normal(0, rng.uniform(2, 10), c.shape)
    return np.clip(c, 0, 255).astype(np.uint8)


def clean(patch, box):
    return crop(patch, box, CRNNRecognizer.crop_pad)


def batches(samples, bs, rng, train):
    idx = list(range(len(samples)))
    if train:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [samples[j] for j in idx[i:i + bs]]
        x = np.stack([to_input(augment(p, b, rng) if train else clean(p, b)) for p, b, _ in chunk])
        yield torch.from_numpy(x), [t for _, _, t in chunk]


def evaluate(model, samples, device):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, t in batches(samples, 512, random.Random(0), train=False):
            preds += [p for p, _ in greedy_decode(model(x.to(device)))]
            gts += t
    num = [(p, g) for p, g in zip(preds, gts) if g]
    non = [p for p, g in zip(preds, gts) if not g]
    return (sum(p == g for p, g in num) / max(1, len(num)),
            sum(p == "" for p in non) / max(1, len(non)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "weights" / "recognizer_crnn.pt")
    args = ap.parse_args()

    rng = random.Random(0)
    torch.manual_seed(0)
    np.random.seed(0)
    print("Loading crops ...")
    train, val = load_samples("train"), load_samples("val")
    print(f"train {len(train)} crops ({sum(1 for s in train if s[2])} numeric), "
          f"val {len(val)} crops ({sum(1 for s in val if s[2])} numeric)")

    model = CRNN().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    hist, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, texts in batches(train, args.batch, rng, train=True):
            x = x.to(args.device)
            lp = model(x)  # (T,B,C)
            targets = torch.tensor([c for t in texts for c in encode(t)], dtype=torch.long)
            tlen = torch.tensor([len(t) for t in texts], dtype=torch.long)
            ilen = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
            loss = ctc(lp.float().cpu(), targets, ilen, tlen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * x.shape[0]
            n += x.shape[0]
        acc, rej = evaluate(model, val, args.device)
        hist.append({"epoch": ep, "loss": tot / n, "val_numeric_acc": acc, "val_nonfloor_empty": rej})
        flag = ""
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "charset": "0123456789-", "val_numeric_acc": acc}, args.out)
            flag = "  * saved"
        print(f"epoch {ep:3d}  loss {tot / n:.4f}  val full-number acc {acc:.3f}  "
              f"non-floor->empty {rej:.3f}  ({time.time() - t0:.0f}s){flag}")

    (ROOT / "runs" / "recognizer").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(ROOT / "runs" / "recognizer" / "history.csv", index=False)
    print(f"Best val full-number accuracy {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
