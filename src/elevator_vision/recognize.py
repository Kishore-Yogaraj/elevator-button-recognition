"""Recognizers (stage 2: read the floor number on a button crop).

All recognizers take a list of BGR crops and return (text, confidence) pairs.
text is "" when nothing confident / numeric was read.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

_NUMERIC = re.compile(r"-?\d+")


def crop(image: np.ndarray, box, pad_frac: float = 0.1) -> np.ndarray:
    """Crop a box with a little context padding, clipped to the image."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((8, 8, 3), np.uint8)
    return image[y1:y2, x1:x2]


def preprocess(c: np.ndarray, target_h: int = 64) -> np.ndarray:
    """Upscale small crops and boost local contrast (helps on brushed metal and
    glare). Returns a grayscale image."""
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    scale = target_h / max(1, g.shape[0])
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    return g


class Recognizer:
    crop_pad = 0.1  # how much context (fraction of box size) the pipeline crops

    def read(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        raise NotImplementedError


class EasyOCRRecognizer(Recognizer):
    """Configuration 1 recognizer: EasyOCR's pretrained text recognizer, run
    directly on the button crop (its text-detection stage is skipped because
    the YOLO box already tells us where the label is), restricted to digits.

    crop_pad is negative: the crop is shrunk 25% per side, because the round
    bezel around small buttons is otherwise read as a "0" (tuned on val).
    """

    crop_pad = -0.25

    def __init__(self, gpu: bool = True, min_conf: float = 0.0, target_h: int = 48,
                 allowlist: str = "0123456789-", try_inverted: bool = True):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.min_conf, self.target_h = min_conf, target_h
        self.allowlist, self.try_inverted = allowlist, try_inverted

    def _read_one(self, g: np.ndarray) -> tuple[str, float]:
        h, w = g.shape[:2]
        res = self.reader.recognize(g, horizontal_list=[[0, w, 0, h]], free_list=[],
                                    allowlist=self.allowlist, detail=1, paragraph=False)
        if not res:
            return "", 0.0
        _, text, conf = res[0]
        return text.replace(" ", ""), float(conf)

    def read(self, crops):
        out = []
        for c in crops:
            g = preprocess(c, self.target_h)
            cands = [self._read_one(g)]
            if self.try_inverted:  # light digits on dark buttons
                cands.append(self._read_one(255 - g))
            cands = [(t, p) for t, p in cands if _NUMERIC.fullmatch(t)]
            if not cands:
                out.append(("", 0.0))
                continue
            t, p = max(cands, key=lambda x: x[1])
            out.append((t, p) if p >= self.min_conf else ("", p))
        return out


class DigitCNNRecognizer(Recognizer):
    """Configuration 3 (stub): a small trained CNN digit classifier.

    To implement (see README 'Extending'): segment the crop into digit blobs
    (Otsu threshold + connected components, sorted left-to-right), classify
    each with a CNN trained on digit crops (e.g. from the numeric GT boxes in
    data/processed/annotations.json, single-digit labels give clean digit
    samples), then join digits into the full floor number. Return the product
    of per-digit softmax confidences as the confidence.
    """

    def __init__(self, weights=None, **kwargs):
        raise NotImplementedError(
            "CNN digit recognizer is a planned comparison (proposal config 3). "
            "See the class docstring and README 'Extending' section.")
