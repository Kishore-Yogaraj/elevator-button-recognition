"""Build a ready-to-use pipeline from configs/pipeline.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = ROOT / "configs" / "pipeline.yaml"
THRESHOLD_FILE = ROOT / "configs" / "selection_threshold.yaml"


def load_config(path: Path | str = DEFAULT_CFG, **overrides) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("weights", "recognizer_weights"):
        if cfg.get(key):
            w = Path(cfg[key])
            cfg[key] = str(w if w.is_absolute() else ROOT / w)
    return cfg


def build_pipeline(cfg: dict):
    from .detect import YoloDetector
    from .pipeline import Pipeline, PipelineConfig

    if not Path(cfg["weights"]).exists():
        raise SystemExit(f"Detector weights not found: {cfg['weights']}\n"
                         "Train with scripts/train_detector.py or download the released "
                         "weights (see README).")
    det = YoloDetector(cfg["weights"], conf=cfg["det_conf"], iou=cfg["det_iou"],
                       imgsz=cfg["imgsz"], device=cfg.get("device"))
    rec = build_recognizer(cfg)
    return Pipeline(det, rec, PipelineConfig(min_button_conf=cfg["det_conf"], min_panel_conf=cfg["det_conf"]))


def build_recognizer(cfg: dict):
    kind = cfg.get("recognizer", "crnn")
    on_cpu = str(cfg.get("device")) == "cpu"
    if kind == "easyocr":
        from .recognize import EasyOCRRecognizer
        return EasyOCRRecognizer(gpu=cfg.get("ocr_gpu", True) and not on_cpu,
                                 target_h=cfg["ocr_target_height"])
    if kind == "crnn":
        from .crnn import CRNNRecognizer
        if not Path(cfg["recognizer_weights"]).exists():
            raise SystemExit(f"Recognizer weights not found: {cfg['recognizer_weights']}\n"
                             "Train with scripts/train_recognizer.py, download the released weights "
                             "(see README), or use --recognizer easyocr.")
        return CRNNRecognizer(cfg["recognizer_weights"], device="cpu" if on_cpu else None)
    if kind == "digit_cnn":
        from .recognize import DigitCNNRecognizer
        return DigitCNNRecognizer()
    raise SystemExit(f"Unknown recognizer '{kind}' (use crnn, easyocr or digit_cnn)")


def load_threshold(recognizer: str = "crnn", default: float = 0.5) -> dict:
    """{"floor": t, "hall": t} picked on val by scripts/sweep_threshold.py (per recognizer)."""
    if THRESHOLD_FILE.exists():
        data = yaml.safe_load(THRESHOLD_FILE.read_text()) or {}
        if recognizer in data:
            return {k: float(data[recognizer][k]["threshold"]) for k in ("floor", "hall")}
    print(f"[warn] no threshold for '{recognizer}' in {THRESHOLD_FILE.name} "
          f"(run scripts/sweep_threshold.py); using default {default}")
    return {"floor": default, "hall": default}
