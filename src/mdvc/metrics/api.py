"""Thin, test-covered wrapper around the vendored Vid2Seq/Scenic DVC evaluator.

Per video we get: CIDEr, METEOR (legacy tIoU-matched protocol averaged over
thresholds), localisation Precision/Recall at each tIoU threshold, and SODA_c
(METEOR-based, order-preserving DP). All values are in [0, 1]; papers report x100.

Conventions (state them in the paper):
  * Per-video scores, then mean over videos (Vid2Seq protocol, CIDEr included).
  * Multiple reference sets (ViTT dev/test, ActivityNet val_1/val_2): P/R take the
    best set (evaluator behaviour); SODA_c is reported both as the mean over a
    video's sets (`SODA_c`) and Vid2Seq-style (`SODA_c_vid2seq`: per-set mean
    over videos that have that set, then averaged over sets).
  * A video with zero parsed predictions scores 0 on everything (the evaluator
    cannot score an empty list); it still counts in the denominator.
Requires Java on PATH (METEOR and the PTB tokenizer).
"""

from __future__ import annotations

import random

import numpy as np

from ..types import Event, Sample
from . import dvc_eval


def tiou(a: tuple[float, float] | list[float], b: tuple[float, float] | list[float]) -> float:
    return dvc_eval.iou(tuple(a), tuple(b))


def _zero_record(key: str, thresholds, n_sets: int) -> dict:
    rec = {"key": key, "n_preds": 0, "CIDER": 0.0, "METEOR": 0.0, "SODA_c": 0.0,
           "Precision_Mean": 0.0, "Recall_Mean": 0.0, "F1_Score": 0.0}
    for t in thresholds:
        rec[f"Precision@{t}"] = 0.0
        rec[f"Recall@{t}"] = 0.0
    for k in range(1, n_sets + 1):
        rec[f"SODA_c_{k}"] = 0.0
    return rec


def evaluate_videos(predictions: dict[str, list[Event]], samples: list[Sample],
                    tiou_thresholds=(0.3, 0.5, 0.7, 0.9), soda: bool = True,
                    seed: int = 0) -> list[dict]:
    """Score every sample. Missing prediction entries count as empty."""
    random.seed(seed)  # evaluator pads unmatched predictions with random strings
    thresholds = tuple(float(t) for t in tiou_thresholds)
    pred_segs, gt_segs, pred_caps, gt_caps, splits, keys = [], [], [], [], [], []
    records: dict[str, dict] = {}
    for s in samples:
        preds = sorted(predictions.get(s.video_id, []), key=lambda e: (e.start, e.end))
        if not preds:
            records[s.video_id] = _zero_record(s.video_id, thresholds, len(s.references))
            continue
        segs, caps, spl = [], [], []
        for k, ref in enumerate(s.references, start=1):
            for e in ref:
                segs.append([e.start, e.end])
                caps.append(e.text)
                spl.append(k)
        pred_segs.append(np.array([[e.start, e.end] for e in preds], dtype=float))
        pred_caps.append([e.text for e in preds])
        gt_segs.append(np.array(segs, dtype=float))
        gt_caps.append(caps)
        splits.append(np.array(spl))
        keys.append(s.video_id)

    if keys:
        captured: list[dict] = []
        orig = dvc_eval.evaluate_single_dense_captions

        def _capture(*a, **kw):
            res = orig(*a, **kw)
            captured.append(dict(res))
            return res

        dvc_eval.evaluate_single_dense_captions = _capture
        try:
            dvc_eval.evaluate_dense_captions(pred_segs, gt_segs, pred_caps, gt_caps,
                                             splits, keys, thresholds, soda=soda)
        finally:
            dvc_eval.evaluate_single_dense_captions = orig
        for res in captured:
            sets = {k: float(v) for k, v in res.items() if str(k).startswith("SODA_c_")}
            if sets:
                res["SODA_c"] = float(np.mean(list(sets.values())))
            for k in ("CIDER", "METEOR"):
                if k in res:
                    res[k] = float(res[k])
            records[res["key"]] = res
    out = []
    for s in samples:
        rec = records[s.video_id]
        rec["duration"] = s.duration
        rec["n_refs"] = [len(r) for r in s.references]
        out.append(rec)
    return out


def _boot_ci(vals: np.ndarray, n: int, rng: np.random.Generator) -> tuple[float, float]:
    if n <= 0 or len(vals) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(per_video: list[dict], bootstrap: int = 1000, seed: int = 0) -> dict:
    """Mean over videos with 95% percentile-bootstrap CIs (resampling videos)."""
    rng = np.random.default_rng(seed)
    if not per_video:
        return {"n_videos": 0}
    keys = sorted({k for r in per_video for k, v in r.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)
                   and k not in ("duration",) and not k.startswith("SODA_c_")})
    out: dict = {"n_videos": len(per_video)}
    for k in keys:
        vals = np.array([float(r.get(k, 0.0)) for r in per_video], dtype=float)
        lo, hi = _boot_ci(vals, bootstrap, rng)
        out[k] = {"mean": float(vals.mean()), "ci95": [lo, hi]}
    p, r = out["Precision_Mean"]["mean"], out["Recall_Mean"]["mean"]
    out["F1_of_means"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    # Vid2Seq-style SODA over reference sets.
    set_keys = sorted({k for rec in per_video for k in rec if k.startswith("SODA_c_")})
    if set_keys:
        per_set = []
        for k in set_keys:
            vals = [float(rec[k]) for rec in per_video if k in rec and float(rec[k]) >= 0]
            if vals:
                per_set.append(np.mean(vals))
        out["SODA_c_vid2seq"] = float(np.mean(per_set)) if per_set else 0.0
    return out


def aggregate_by_duration(per_video: list[dict], edges: list[float], **kw) -> dict:
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in per_video if r.get("duration") is not None and lo <= r["duration"] < hi]
        out[f"[{lo:g},{hi:g})s"] = aggregate(sub, **kw)
    return out
