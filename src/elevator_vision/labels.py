"""Label taxonomy: maps the source dataset's per-button text classes onto the
classes this project uses.

The source dataset (Sun Moon University "Elevator Button Recognition", Roboflow,
CC BY 4.0) labels every box with the *text* on the button (e.g. "12", "B1",
"open", "up"). We separate localization from recognition (see proposal), so the
detector only learns *where* buttons/panels are; the text is kept on the side as
ground truth for the OCR / selection evaluation.
"""
from __future__ import annotations

import re

# Detector classes (YOLO class ids follow list order).
DETECTOR_CLASSES = ["button", "car_panel", "hall_panel"]
BUTTON, CAR_PANEL, HALL_PANEL = 0, 1, 2

# Source labels that are not pressable buttons -> dropped entirely.
NON_BUTTON = {
    "led", "indicator", "keyhole", "bt_keyhole", "speaker", "switch",
    "bt_switch", "key", "hat",
}

# Source labels meaning a hallway direction button.
UP_LABELS = {"up", "U", "UP"}
DOWN_LABELS = {"down", "D", "DN"}
HALL_LABELS = UP_LABELS | DOWN_LABELS | {"updown"}

_NUMERIC = re.compile(r"-?\d+")


def is_button(src_label: str) -> bool:
    return not (src_label.startswith("text") or src_label in NON_BUTTON)


def is_numeric(label: str) -> bool:
    """In scope for recognition: pure (optionally negative) floor numbers."""
    return bool(_NUMERIC.fullmatch(label))


def direction_of(src_label: str) -> str | None:
    if src_label in UP_LABELS:
        return "up"
    if src_label in DOWN_LABELS:
        return "down"
    return None


def is_hallway_image(button_labels: list[str]) -> bool:
    """An image is treated as a hallway panel if it has at least one Up/Down
    button and at most one other button (e.g. a blurred/empty neighbour)."""
    hall = [b for b in button_labels if b in HALL_LABELS]
    other = [b for b in button_labels if b not in HALL_LABELS]
    return len(hall) >= 1 and len(other) <= 1
