"""Fast unit tests for the pure-Python logic (no model, no GPU needed).

Run:  pytest -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elevator_vision import labels as L  # noqa: E402
from elevator_vision.boxes import cluster_boxes, iou, xyxy_to_yolo, yolo_to_xyxy  # noqa: E402
from elevator_vision.detect import Detection  # noqa: E402
from elevator_vision.hallway import assign_directions  # noqa: E402
from elevator_vision.pipeline import Pipeline  # noqa: E402
from elevator_vision.recognize import Recognizer  # noqa: E402
from elevator_vision.select import normalize_request, select_button  # noqa: E402


def test_yolo_roundtrip():
    box = (10, 20, 50, 100)
    y = xyxy_to_yolo(*box, 200, 400)
    assert np.allclose(yolo_to_xyxy(*y, 200, 400), box)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_cluster_two_panels():
    left = [(0, y, 10, y + 10) for y in range(0, 60, 15)]
    right = [(200, y, 210, y + 10) for y in range(0, 60, 15)]
    groups = cluster_boxes(left + right)
    assert sorted(len(g) for g in groups) == [4, 4]


def test_label_rules():
    assert L.is_numeric("12") and L.is_numeric("-1") and not L.is_numeric("B1")
    assert not L.is_button("led") and not L.is_button("text_OPEN") and L.is_button("open")
    assert L.is_hallway_image(["up", "down"]) and L.is_hallway_image(["up", "blur"])
    assert not L.is_hallway_image(["up", "down", "1", "2"])


def test_hallway_up_down_by_position():
    top, bottom = (0, 0, 10, 10), (0, 30, 10, 40)
    assert assign_directions([bottom, top]) == ["down", "up"]
    assert assign_directions([top]) == [None]
    # side by side is not the assumed layout -> no guess
    assert assign_directions([(0, 0, 10, 10), (30, 0, 40, 10)]) == [None, None]


def test_normalize_request():
    assert normalize_request("05") == "5"
    assert normalize_request("-01") == "-1"
    assert normalize_request("UP") == "up" and normalize_request("dn") == "down"


class FakeOCR(Recognizer):
    def __init__(self, texts):
        self.texts = texts

    def read(self, crops):
        return [self.texts.pop(0) for _ in crops]


def test_pipeline_and_selection():
    img = np.zeros((200, 200, 3), np.uint8)
    dets = [
        Detection((0, 0, 100, 200), "car_panel", 0.9),
        Detection((10, 10, 30, 30), "button", 0.9),
        Detection((10, 50, 30, 70), "button", 0.8),
        Detection((120, 0, 200, 120), "hall_panel", 0.8),
        Detection((140, 10, 160, 30), "button", 0.9),
        Detection((140, 60, 160, 80), "button", 0.9),
    ]
    pipe = Pipeline(detector=None, recognizer=FakeOCR([("5", 0.9), ("6", 0.4)]))
    r = pipe.run(img, detections=dets)
    kinds = [(b["kind"], b["label"]) for b in r["buttons"]]
    assert kinds == [("floor", "5"), ("floor", "6"), ("hall", "up"), ("hall", "down")]
    assert select_button(r, "5", 0.5)["label"] == "5"
    assert select_button(r, "6", 0.5) is None          # 0.8*0.4 below threshold -> reject
    assert select_button(r, "7", 0.0) is None          # not present -> reject
    assert select_button(r, "up", 0.5)["box"] == [140, 10, 160, 30]


def test_nested_hall_panels_keep_pair_together():
    img = np.zeros((400, 200, 3), np.uint8)
    dets = [Detection((50, 50, 150, 150), "hall_panel", 0.60),   # around upper button only
            Detection((50, 250, 150, 350), "hall_panel", 0.57),  # around lower button only
            Detection((45, 45, 155, 355), "hall_panel", 0.53),   # around both
            Detection((80, 80, 120, 120), "button", 0.9),
            Detection((80, 280, 120, 320), "button", 0.8)]
    r = Pipeline(detector=None, recognizer=FakeOCR([])).run(img, detections=dets)
    assert len(r["panels"]) == 1
    assert [b["label"] for b in r["buttons"]] == ["up", "down"]


def test_unreadable_vertical_pair_becomes_hallway():
    img = np.zeros((200, 200, 3), np.uint8)
    dets = [Detection((0, 0, 60, 120), "car_panel", 0.9),
            Detection((10, 10, 40, 40), "button", 0.9),
            Detection((10, 70, 40, 100), "button", 0.9)]
    pipe = Pipeline(detector=None, recognizer=FakeOCR([("", 0.0), ("", 0.0)]))
    r = pipe.run(img, detections=dets)
    assert r["panels"][0]["type"] == "hall_panel"
    assert [b["label"] for b in r["buttons"]] == ["up", "down"]
