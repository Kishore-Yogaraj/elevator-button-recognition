"""Full perception pipeline: detect -> group into panels -> recognize -> label.

Output for one image (also what run_pipeline.py writes as JSON):

    {"panels":  [{"id", "box", "type": "car_panel"|"hall_panel", "conf"}],
     "buttons": [{"box", "det_conf", "panel_id", "kind": "floor"|"hall",
                  "label": "12" | "up" | "down" | "", "rec_conf", "score"}],
     "timing_ms": {"detect", "recognize", "total"}}

`score` is the combined confidence used for selection: det_conf * rec_conf for
floor buttons, det_conf * panel_conf for hallway buttons.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .boxes import contains_center
from .detect import Detection, Detector
from .hallway import assign_directions, is_vertical_pair
from .recognize import Recognizer, crop


def suppress_nested(panels: list[Detection], frac: float = 0.8) -> list[Detection]:
    """Drop a panel that lies mostly (>= frac of its area) inside a larger
    panel of the same type. The detector sometimes boxes each hallway button
    as its own panel *and* the pair as one panel; keeping only the outer box
    keeps the Up/Down pair together. The outer panel inherits the highest
    confidence of the panels it absorbs (they are evidence for it)."""
    area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    kept: list[Detection] = []
    for p in sorted(panels, key=lambda d: -area(d.box)):
        host = None
        for q in kept:
            if q.cls != p.cls:
                continue
            ix = max(0.0, min(p.box[2], q.box[2]) - max(p.box[0], q.box[0]))
            iy = max(0.0, min(p.box[3], q.box[3]) - max(p.box[1], q.box[1]))
            if ix * iy >= frac * area(p.box):
                host = q
                break
        if host is None:
            kept.append(Detection(p.box, p.cls, p.conf))
        else:
            host.conf = max(host.conf, p.conf)
    return kept


@dataclass
class PipelineConfig:
    min_button_conf: float = 0.25  # detections below this are ignored
    min_panel_conf: float = 0.25


@dataclass
class Pipeline:
    detector: Detector
    recognizer: Recognizer
    cfg: PipelineConfig = field(default_factory=PipelineConfig)

    def run(self, image: np.ndarray, detections: list[Detection] | None = None) -> dict:
        t0 = time.perf_counter()
        dets = detections if detections is not None else self.detector.predict(image)
        t1 = time.perf_counter()
        out = self.postprocess(image, dets)
        t2 = time.perf_counter()
        out["timing_ms"] = {"detect": (t1 - t0) * 1e3, "recognize": (t2 - t1) * 1e3,
                            "total": (t2 - t0) * 1e3}
        return out

    def postprocess(self, image: np.ndarray, dets: list[Detection]) -> dict:
        panels = suppress_nested([d for d in dets if d.cls != "button" and d.conf >= self.cfg.min_panel_conf])
        panels.sort(key=lambda d: -d.conf)
        buttons = [d for d in dets if d.cls == "button" and d.conf >= self.cfg.min_button_conf]

        # assign each button to the most confident panel containing its center
        panel_of = []
        for b in buttons:
            pid = next((i for i, p in enumerate(panels) if contains_center(p.box, b.box)), None)
            panel_of.append(pid)

        is_hall_panel = [p.cls == "hall_panel" for p in panels]

        # OCR every button that is not in a hallway panel
        to_read = [i for i, pid in enumerate(panel_of) if pid is None or not is_hall_panel[pid]]
        pad = self.recognizer.crop_pad
        reads = self.recognizer.read([crop(image, buttons[i].box, pad) for i in to_read])
        text = {i: r for i, r in zip(to_read, reads)}

        # proposal fallback: a car_panel holding exactly two vertically stacked
        # buttons with no readable number is treated as a hallway panel
        for pid, p in enumerate(panels):
            if is_hall_panel[pid]:
                continue
            members = [i for i, q in enumerate(panel_of) if q == pid]
            if (len(members) == 2 and all(text[i][0] == "" for i in members)
                    and is_vertical_pair(buttons[members[0]].box, buttons[members[1]].box)):
                is_hall_panel[pid] = True

        records = [None] * len(buttons)
        for pid, p in enumerate(panels):
            if not is_hall_panel[pid]:
                continue
            members = [i for i, q in enumerate(panel_of) if q == pid]
            dirs = assign_directions([buttons[i].box for i in members])
            for i, d in zip(members, dirs):
                records[i] = {"kind": "hall", "label": d or "", "rec_conf": p.conf,
                              "score": buttons[i].conf * p.conf if d else 0.0}
        for i, b in enumerate(buttons):
            if records[i] is None:
                t, c = text.get(i, ("", 0.0))
                records[i] = {"kind": "floor", "label": t, "rec_conf": c, "score": b.conf * c if t else 0.0}

        return {
            "panels": [{"id": i, "box": list(p.box),
                        "type": "hall_panel" if is_hall_panel[i] else "car_panel", "conf": p.conf}
                       for i, p in enumerate(panels)],
            "buttons": [{"box": list(b.box), "det_conf": b.conf, "panel_id": panel_of[i], **records[i]}
                        for i, b in enumerate(buttons)],
        }
