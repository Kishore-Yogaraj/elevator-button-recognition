"""Requested-button selection.

Given the pipeline output and a request ("5", "-1", "up", "down"), return the
button to press, or None (= reject). Rejecting is preferred over a wrong
selection: a candidate is only accepted if its combined score clears a
threshold chosen on the validation set (scripts/sweep_threshold.py). Floor
and hallway requests get separate thresholds because their scores are built
differently (detector x OCR confidence vs detector x panel confidence).
"""
from __future__ import annotations


def normalize_request(req: str) -> str:
    r = str(req).strip().lower()
    if r in {"u", "up", "^"}:
        return "up"
    if r in {"d", "dn", "down", "v"}:
        return "down"
    if r.lstrip("-").isdigit():
        return str(int(r))  # "05" -> "5", "-01" -> "-1"
    return r


def select_button(result: dict, request: str, threshold) -> dict | None:
    """threshold: float, or {"floor": t1, "hall": t2} (what sweep_threshold.py picks)."""
    req = normalize_request(request)
    kind = "hall" if req in {"up", "down"} else "floor"
    if isinstance(threshold, dict):
        threshold = threshold[kind]
    cands = [b for b in result["buttons"]
             if b["kind"] == kind and normalize_request(b["label"]) == req and b["label"]]
    if not cands:
        return None
    best = max(cands, key=lambda b: b["score"])
    return best if best["score"] >= threshold else None
