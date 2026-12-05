"""Small box utilities. Boxes are (x1, y1, x2, y2) in pixels unless noted."""
from __future__ import annotations

import numpy as np


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    return (
        (cx - w / 2) * img_w,
        (cy - h / 2) * img_h,
        (cx + w / 2) * img_w,
        (cy + h / 2) * img_h,
    )


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x1, x2 = max(0.0, x1), min(float(img_w), x2)
    y1, y2 = max(0.0, y1), min(float(img_h), y2)
    return (
        (x1 + x2) / 2 / img_w,
        (y1 + y2) / 2 / img_h,
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    )


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def iou_matrix(A, B) -> np.ndarray:
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = iou(a, b)
    return M


def box_gap(a, b) -> float:
    """Edge-to-edge distance between two boxes (0 if they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def union_box(boxes, margin_frac=0.0, img_w=None, img_h=None):
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    if margin_frac:
        sizes = [max(b[2] - b[0], b[3] - b[1]) for b in boxes]
        m = margin_frac * float(np.median(sizes))
        x1, y1, x2, y2 = x1 - m, y1 - m, x2 + m, y2 + m
    if img_w is not None:
        x1, x2 = max(0.0, x1), min(float(img_w), x2)
    if img_h is not None:
        y1, y2 = max(0.0, y1), min(float(img_h), y2)
    return (x1, y1, x2, y2)


def cluster_boxes(boxes, gap_factor=2.0) -> list[list[int]]:
    """Group boxes into panels: two buttons belong to the same panel if the
    gap between them is below gap_factor * median button size (single-link
    connected components). Returns a list of index groups."""
    n = len(boxes)
    if n == 0:
        return []
    size = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in boxes]))
    thr = gap_factor * size
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if box_gap(boxes[i], boxes[j]) <= thr:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def contains_center(outer, inner) -> bool:
    cx, cy = center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]
