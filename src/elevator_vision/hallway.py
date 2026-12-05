"""Hallway call-button logic.

Assumption from the proposal: a hallway panel has (up to) two physical buttons
stacked vertically; the upper one means Up and the lower one means Down. No
arrow symbols are read.
"""
from __future__ import annotations

from .boxes import center


def is_vertical_pair(b1, b2) -> bool:
    """Two boxes are a vertical pair if one is clearly above the other and
    they overlap horizontally."""
    (x1, y1), (x2, y2) = center(b1), center(b2)
    w = max(b1[2] - b1[0], b2[2] - b2[0])
    h = max(b1[3] - b1[1], b2[3] - b2[1])
    return abs(x1 - x2) < 0.75 * w and abs(y1 - y2) > 0.5 * h


def assign_directions(button_boxes: list) -> list[str | None]:
    """Return 'up'/'down' per button for a hallway panel.

    2 buttons stacked vertically -> top = up, bottom = down.
    1 button  -> None (cannot tell from position alone; reported as 'call').
    >2 buttons -> topmost = up, bottommost = down, rest None.
    """
    n = len(button_boxes)
    if n == 0:
        return []
    if n == 1:
        return [None]
    order = sorted(range(n), key=lambda i: center(button_boxes[i])[1])
    out: list[str | None] = [None] * n
    top, bottom = order[0], order[-1]
    if n == 2 and not is_vertical_pair(button_boxes[top], button_boxes[bottom]):
        return out  # side-by-side: not the assumed layout, refuse to guess
    out[top], out[bottom] = "up", "down"
    return out
