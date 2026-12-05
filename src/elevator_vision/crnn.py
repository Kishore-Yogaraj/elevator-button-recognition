"""A small CRNN (CNN + BiLSTM + CTC) text recognizer for floor numbers.

Why: the button crops in this dataset are tiny (~25x35 px) and off-the-shelf
OCR mistakes the round bezel for a "0". A CRNN is the standard OCR
architecture; trained on this dataset's crops it reads whole multi-digit
numbers (e.g. "12", "-1") without a class per floor and without explicit digit
segmentation, so it stays an *OCR* stage in the detector + OCR design.

Charset: digits and "-" (basement floors like -1). Buttons that are not floor
numbers (open, close, alarm, B1, ...) are trained with an empty target, so the
model learns to output nothing for them (-> not selectable).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from .recognize import Recognizer

CHARSET = "0123456789-"
BLANK = 0  # CTC blank index; char i -> index i+1
IMG_H, IMG_W = 48, 96


def encode(text: str) -> list[int]:
    return [CHARSET.index(c) + 1 for c in text]


def to_input(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR crop -> float32 (1, H, W) in [0,1], aspect-preserving letterbox."""
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = g.shape[:2]
    s = min(IMG_H / max(h, 1), IMG_W / max(w, 1))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_CUBIC)
    out = np.full((IMG_H, IMG_W), int(np.median(g)), np.uint8)
    y0, x0 = (IMG_H - nh) // 2, (IMG_W - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = g
    out = out.astype(np.float32) / 255.0
    out = (out - out.mean()) / (out.std() + 1e-6)  # per-crop normalization (glare, dark panels)
    return out[None]


class CRNN(nn.Module):
    def __init__(self, n_classes: int = len(CHARSET) + 1, hidden: int = 128):
        super().__init__()

        def block(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(pool))

        self.cnn = nn.Sequential(
            block(1, 32, (2, 2)),
            block(32, 64, (2, 2)),
            block(64, 128, (2, 1)),  # H/8 x W/4
            block(128, 192, (1, 1)),
            nn.AdaptiveAvgPool2d((1, None)),  # collapse height -> 1 x W/4 time steps
            nn.Dropout(0.2),
        )
        self.rnn = nn.LSTM(192, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):  # x: (B,1,H,W) -> log-probs (T,B,C)
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # (B, T=W/4, 192)
        f, _ = self.rnn(f)
        return self.fc(f).log_softmax(-1).permute(1, 0, 2)


def greedy_decode(log_probs: torch.Tensor) -> list[tuple[str, float]]:
    """(T,B,C) log-probs -> [(text, confidence)]. Confidence = product of the
    max probability at every time step (any uncertain step lowers it)."""
    lp = log_probs.detach().float().cpu()
    best_lp, best = lp.max(-1)  # (T,B)
    out = []
    for b in range(best.shape[1]):
        seq, prev = [], BLANK
        for t in best[:, b].tolist():
            if t != prev and t != BLANK:
                seq.append(CHARSET[t - 1])
            prev = t
        out.append(("".join(seq), float(best_lp[:, b].sum().exp())))
    return out


class CRNNRecognizer(Recognizer):
    crop_pad = 0.05

    def __init__(self, weights, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CRNN().to(self.device).eval()
        state = torch.load(weights, map_location=self.device)
        self.model.load_state_dict(state["model"] if "model" in state else state)

    @torch.no_grad()
    def read(self, crops):
        if not crops:
            return []
        x = torch.from_numpy(np.stack([to_input(c) for c in crops])).to(self.device)
        out = []
        for i in range(0, len(x), 256):
            out += greedy_decode(self.model(x[i:i + 256]))
        return [(t, p) if t and t.lstrip("-").isdigit() else ("", p) for t, p in out]
