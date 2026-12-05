"""Drawing helpers for pipeline output and ground truth."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {  # BGR
    "car_panel": (255, 160, 0),
    "hall_panel": (200, 0, 200),
    "floor": (0, 200, 0),
    "hall": (0, 140, 255),
    "unread": (150, 150, 150),
    "selected": (0, 0, 255),
}


def _put(img, text, x, y, color, scale):
    th = max(1, int(round(scale * 2)))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    y = max(int(y), tht + 2)
    cv2.rectangle(img, (int(x), y - tht - 2), (int(x) + tw + 2, y + 2), color, -1)
    cv2.putText(img, text, (int(x) + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)


def draw_result(image: np.ndarray, result: dict, selected: dict | None = None,
                show_conf: bool = True) -> np.ndarray:
    img = image.copy()
    scale = max(0.35, min(img.shape[:2]) / 1200)
    lw = max(1, int(round(min(img.shape[:2]) / 400)))
    for p in result["panels"]:
        x1, y1, x2, y2 = map(int, p["box"])
        c = COLORS[p["type"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, lw + 1)
        _put(img, f'{p["type"].replace("_panel", "")} {p["conf"]:.2f}' if show_conf else p["type"],
             x1, y1 - 2, c, scale)
    for b in result["buttons"]:
        x1, y1, x2, y2 = map(int, b["box"])
        key = b["kind"] if b["label"] else "unread"
        c = COLORS[key]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, lw)
        if b["label"]:
            txt = b["label"].upper() if b["kind"] == "hall" else b["label"]
            if show_conf:
                txt += f' {b["score"]:.2f}'
            _put(img, txt, x1, y1 - 1, c, scale)
    if selected is not None:
        x1, y1, x2, y2 = map(int, selected["box"])
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), COLORS["selected"], lw + 2)
    return img


def draw_ground_truth(image: np.ndarray, ann: dict) -> np.ndarray:
    img = image.copy()
    for p in ann["panels"]:
        x1, y1, x2, y2 = map(int, p["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[p["type"]], 2)
    for b in ann["buttons"]:
        x1, y1, x2, y2 = map(int, b["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS["floor"], 1)
        _put(img, b["text"], x1, y1 - 1, COLORS["floor"], 0.35)
    return img
