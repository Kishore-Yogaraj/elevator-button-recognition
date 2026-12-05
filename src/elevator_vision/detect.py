"""Detectors (stage 1: localization).

All detectors return a list of Detection objects in original-image pixels, so
the rest of the pipeline does not care which detector produced them. That is
what lets the proposal's configuration 2 (Faster R-CNN) plug in later.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .labels import DETECTOR_CLASSES


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 pixels
    cls: str                                # "button" | "car_panel" | "hall_panel"
    conf: float


class Detector:
    """Interface. `predict` takes a BGR (OpenCV) image."""

    def predict(self, image: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def predict_batch(self, images: list[np.ndarray]) -> list[list[Detection]]:
        return [self.predict(im) for im in images]


class YoloDetector(Detector):
    """Configuration 1: fine-tuned Ultralytics YOLO."""

    def __init__(self, weights: str | Path, conf: float = 0.25, iou: float = 0.6,
                 imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        names = self.model.names
        self.names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)

    def _convert(self, result) -> list[Detection]:
        out = []
        b = result.boxes
        for xyxy, c, p in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
            out.append(Detection(tuple(float(v) for v in xyxy), self.names[int(c)], float(p)))
        return out

    def predict_batch(self, images):
        results = self.model.predict(images, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                     device=self.device, verbose=False, max_det=300)
        return [self._convert(r) for r in results]

    def predict(self, image):
        return self.predict_batch([image])[0]


class FasterRCNNDetector(Detector):
    """Configuration 2 (stub): torchvision Faster R-CNN with the same 3 classes.

    To implement: build `torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`
    with num_classes=len(DETECTOR_CLASSES)+1, train it on data/processed (the
    YOLO txt labels convert with elevator_vision.boxes.yolo_to_xyxy), then map
    its outputs to Detection objects here. Everything downstream (OCR, hallway
    logic, selection, evaluate.py) works unchanged.
    """

    classes = DETECTOR_CLASSES

    def __init__(self, weights: str | Path, **kwargs):
        raise NotImplementedError(
            "Faster R-CNN detector is a planned comparison (proposal config 2). "
            "See the class docstring and README 'Extending' section.")
