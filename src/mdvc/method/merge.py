"""Stage 2: duplicate / overlap merging.

SODA_c's one-to-one matching divides by |P|, so every duplicate of a correct
event costs precision. Greedy NMS-style merge, repeated to a fixed point:

  overlap merge   tIoU(a, b) >= tau and sim(a, b) >= sigma
  adjacent merge  0 <= gap(a, b) <= max_gap and sim(a, b) >= sigma_adjacent
                  (off by default: set max_gap > 0 to enable)

Merged span: "union" or "mean" of the two spans. Merged caption: "longer" or
"first" (earlier start). Guard against over-merging genuinely repeated actions
(e.g. "stir" twice): far-apart events never merge because both rules need
overlap or a small gap; report split/merge failure rates before and after.
Thresholds come from config and must be tuned on a dev split only.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..metrics.api import tiou
from ..types import Event
from .text import similarity


@dataclass
class MergeSettings:
    tau: float = 0.5
    sigma: float = 0.5
    max_gap: float = 0.0
    sigma_adjacent: float = 0.7
    span: str = "union"        # union | mean
    caption: str = "longer"    # longer | first
    similarity: str = "jaccard"


def _combine(a: Event, b: Event, st: MergeSettings) -> Event:
    if st.span == "union":
        s, e = min(a.start, b.start), max(a.end, b.end)
    elif st.span == "mean":
        s, e = (a.start + b.start) / 2, (a.end + b.end) / 2
    else:
        raise ValueError(f"unknown span rule {st.span!r}")
    first, second = (a, b) if (a.start, a.end) <= (b.start, b.end) else (b, a)
    if st.caption == "longer":
        text = a.text if len(a.text) >= len(b.text) else b.text
    elif st.caption == "first":
        text = first.text
    else:
        raise ValueError(f"unknown caption rule {st.caption!r}")
    return Event(s, e, text)


def _should_merge(a: Event, b: Event, st: MergeSettings) -> str | None:
    sim = similarity(a.text, b.text, st.similarity)
    if tiou((a.start, a.end), (b.start, b.end)) >= st.tau and sim >= st.sigma:
        return "overlap"
    if st.max_gap > 0:
        gap = max(a.start, b.start) - min(a.end, b.end)
        if 0 <= gap <= st.max_gap and sim >= st.sigma_adjacent:
            return "adjacent"
    return None


def merge_events(events: list[Event], st: MergeSettings) -> tuple[list[Event], dict]:
    log: dict = {"n_in": len(events), "merges": []}
    ev = sorted(events, key=lambda e: (e.start, e.end))
    changed = True
    while changed:
        changed = False
        for i in range(len(ev)):
            for j in range(i + 1, len(ev)):
                why = _should_merge(ev[i], ev[j], st)
                if why:
                    m = _combine(ev[i], ev[j], st)
                    log["merges"].append({"rule": why, "a": [ev[i].start, ev[i].end, ev[i].text],
                                          "b": [ev[j].start, ev[j].end, ev[j].text],
                                          "into": [m.start, m.end, m.text]})
                    ev = ev[:i] + [m] + ev[i + 1:j] + ev[j + 1:]
                    ev.sort(key=lambda e: (e.start, e.end))
                    changed = True
                    break
            if changed:
                break
    log["n_out"] = len(ev)
    return ev, log
