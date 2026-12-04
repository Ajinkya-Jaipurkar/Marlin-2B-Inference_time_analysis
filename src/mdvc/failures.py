"""Failure-case logging: automatic taxonomy + a CSV for human labels.

Schema (one JSON record per finding, failures.jsonl):
  run, system, video_id, ref_set, duration, effective_fps,
  category      one of CATEGORIES
  source        "pred" | "ref" | "video"
  pred_idx, ref_idx   list[int]   indices into the sorted pred / ref lists
  pred_span, ref_span list[[s, e]]
  pred_text, ref_text list[str]
  tiou          float | None      best / matched tIoU
  start_err, end_err  float | None   signed seconds, pred - ref (boundary errors)
  needs_human   bool              True where the rule only flags a candidate
  human_label   str | None        filled later (e.g. correct_unreferenced / hallucinated)
  human_sublabel, evidence_t, note  filled later
  detail        dict              rule-specific numbers

Rules (thresholds configurable, defaults from the project plan; tune on the pilot):
  format_failure       dropped lines, token-limit hit, end > duration
  boundary_error       matched pair with lo <= tIoU < hi
  boundary_quantised   predicted boundary on the frame-group grid (2 / effective_fps)
  merge                one pred covers >= 50% of two or more refs
  split                two or more preds each >= 80% inside one ref
  missed               ref with max tIoU < miss_tiou to every pred      (human check)
  unmatched_pred       pred with max tIoU < miss_tiou to every ref      (human label)
  redundant            pred pair with tIoU > 0.5 and token-Jaccard > 0.6
  order_error          Kendall tau < 1 between pred and ref order over matched pairs
Matching is SODA's one-to-one order-preserving DP over the tIoU matrix.
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np

from .metrics.api import tiou
from .metrics.dvc_eval import chased_dp_assignment
from .types import Event

CATEGORIES = ["format_failure", "boundary_error", "boundary_quantised", "merge", "split",
              "missed", "unmatched_pred", "redundant", "order_error"]
HUMAN_LABELS = {
    "unmatched_pred": ["correct_unreferenced", "hallucinated", "partially_correct"],
    "missed": ["truly_missed", "merged_into_other", "in_scene_text_only"],
    "content_error": ["object", "action", "attribute", "actor", "count"],
}


@dataclass
class Thresholds:
    boundary_lo: float = 0.3
    boundary_hi: float = 0.7
    miss_tiou: float = 0.3
    merge_cover: float = 0.5
    split_inside: float = 0.8
    redundant_tiou: float = 0.5
    redundant_jaccard: float = 0.6
    grid_tol: float = 0.05


@dataclass
class Finding:
    category: str
    source: str
    video_id: str = ""
    system: str = ""
    run: str = ""
    ref_set: int = 0
    duration: float | None = None
    effective_fps: float | None = None
    pred_idx: list[int] = field(default_factory=list)
    ref_idx: list[int] = field(default_factory=list)
    pred_span: list[list[float]] = field(default_factory=list)
    ref_span: list[list[float]] = field(default_factory=list)
    pred_text: list[str] = field(default_factory=list)
    ref_text: list[str] = field(default_factory=list)
    tiou: float | None = None
    start_err: float | None = None
    end_err: float | None = None
    needs_human: bool = False
    human_label: str | None = None
    human_sublabel: str | None = None
    evidence_t: float | None = None
    note: str = ""
    detail: dict = field(default_factory=dict)


def _overlap(a: Event, b: Event) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def _kendall_tau(order: list[int]) -> float:
    n = len(order)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i, j in combinations(range(n), 2):
        if order[i] < order[j]:
            conc += 1
        elif order[i] > order[j]:
            disc += 1
    return (conc - disc) / (n * (n - 1) / 2)


def match(preds: list[Event], refs: list[Event]) -> list[tuple[int, int]]:
    """SODA-style one-to-one order-preserving matching on tIoU. Returns (ref, pred)."""
    if not preds or not refs:
        return []
    m = np.array([[tiou((r.start, r.end), (p.start, p.end)) for p in preds] for r in refs])
    _, pairs = chased_dp_assignment(m)
    return [(int(i), int(j)) for i, j in pairs if m[i, j] > 0]


def analyse_video(preds: list[Event], refs: list[Event], *, video_id: str = "",
                  duration: float | None = None, effective_fps: float | None = None,
                  caption_meta: dict | None = None, th: Thresholds | None = None,
                  ref_set: int = 1) -> list[Finding]:
    th = th or Thresholds()
    preds = sorted(preds, key=lambda e: (e.start, e.end))
    refs = sorted(refs, key=lambda e: (e.start, e.end))
    base = dict(video_id=video_id, duration=duration, effective_fps=effective_fps, ref_set=ref_set)
    out: list[Finding] = []

    def P(i):
        return dict(pred_idx=[i], pred_span=[[preds[i].start, preds[i].end]], pred_text=[preds[i].text])

    def R(j):
        return dict(ref_idx=[j], ref_span=[[refs[j].start, refs[j].end]], ref_text=[refs[j].text])

    # format
    cm = caption_meta or {}
    beyond = [i for i, p in enumerate(preds) if duration and p.end > duration + 0.5]
    if cm.get("n_dropped") or cm.get("hit_token_limit") or beyond:
        out.append(Finding("format_failure", "video", **base, detail={
            "n_dropped": cm.get("n_dropped", 0), "hit_token_limit": cm.get("hit_token_limit", False),
            "preds_beyond_duration": beyond, "dropped_lines": cm.get("dropped_lines", [])[:5]}))

    M = np.array([[tiou((r.start, r.end), (p.start, p.end)) for p in preds] for r in refs]) \
        if preds and refs else np.zeros((len(refs), len(preds)))
    pairs = match(preds, refs)

    for j, i in pairs:
        v = M[j, i]
        if th.boundary_lo <= v < th.boundary_hi:
            out.append(Finding("boundary_error", "pred", **base, **P(i), **{
                k: v2 for k, v2 in R(j).items()}, tiou=float(v),
                start_err=preds[i].start - refs[j].start, end_err=preds[i].end - refs[j].end))

    if effective_fps and effective_fps > 0:
        grid = 2.0 / effective_fps
        for i, p in enumerate(preds):
            on = [abs(x / grid - round(x / grid)) * grid <= th.grid_tol for x in (p.start, p.end)]
            if all(on) and grid > 1.0 + 1e-6:
                out.append(Finding("boundary_quantised", "pred", **base, **P(i),
                                   detail={"grid_s": grid}))

    for i, p in enumerate(preds):
        covered = [j for j, r in enumerate(refs) if r.end > r.start and _overlap(p, r) / (r.end - r.start) >= th.merge_cover]
        if len(covered) >= 2:
            out.append(Finding("merge", "pred", **base, **P(i), ref_idx=covered,
                               ref_span=[[refs[j].start, refs[j].end] for j in covered],
                               ref_text=[refs[j].text for j in covered]))
    for j, r in enumerate(refs):
        inside = [i for i, p in enumerate(preds) if p.end > p.start and _overlap(p, r) / (p.end - p.start) >= th.split_inside]
        if len(inside) >= 2:
            out.append(Finding("split", "ref", **base, **R(j), pred_idx=inside,
                               pred_span=[[preds[i].start, preds[i].end] for i in inside],
                               pred_text=[preds[i].text for i in inside]))

    for j in range(len(refs)):
        best = float(M[j].max()) if preds else 0.0
        if best < th.miss_tiou:
            out.append(Finding("missed", "ref", **base, **R(j), tiou=best, needs_human=True))
    for i in range(len(preds)):
        best = float(M[:, i].max()) if refs else 0.0
        if best < th.miss_tiou:
            out.append(Finding("unmatched_pred", "pred", **base, **P(i), tiou=best, needs_human=True))

    for a, b in combinations(range(len(preds)), 2):
        v = tiou((preds[a].start, preds[a].end), (preds[b].start, preds[b].end))
        if v > th.redundant_tiou:
            jac = _jaccard(preds[a].text, preds[b].text)
            if jac > th.redundant_jaccard:
                out.append(Finding("redundant", "pred", **base, pred_idx=[a, b],
                                   pred_span=[[preds[a].start, preds[a].end], [preds[b].start, preds[b].end]],
                                   pred_text=[preds[a].text, preds[b].text], tiou=v,
                                   detail={"jaccard": jac}))

    # Ordering: greedy best-tIoU match (not order-preserving, else tau == 1 by construction).
    greedy = [(j, int(M[j].argmax())) for j in range(len(refs)) if preds and M[j].max() >= th.miss_tiou]
    if len(greedy) >= 2:
        tau = _kendall_tau([i for _, i in sorted(greedy)])
        if tau < 1.0:
            out.append(Finding("order_error", "video", **base, detail={"kendall_tau": tau,
                                                                       "pairs": greedy}))
    return out


def write_jsonl(findings: list[Finding], path, mode: str = "a") -> None:
    import json

    with open(path, mode) as f:
        for x in findings:
            f.write(json.dumps(asdict(x)) + "\n")


def write_annotation_csv(findings: list[Finding], path) -> None:
    """Rows for the human pass: only findings that need a human label."""
    cols = ["video_id", "system", "category", "source", "pred_idx", "ref_idx", "pred_span",
            "pred_text", "ref_text", "tiou", "human_label", "human_sublabel", "evidence_t", "note"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for x in findings:
            if not x.needs_human:
                continue
            d = asdict(x)
            w.writerow({c: d.get(c) for c in cols})
