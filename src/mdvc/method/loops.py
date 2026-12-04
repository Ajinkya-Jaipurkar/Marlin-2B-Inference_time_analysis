"""Stage 1: loop detection and truncation.

Small VLMs decoding greedily fall into loops (Qwen notes this for its 2B
models; MMDuet reports it for dense captioning). In Marlin's
"<start - end> text" format a loop shows up as:

  restart     a start time jumping backwards: s_i < s_{i-1} - delta
  recurrence  an event that repeats an earlier one: tIoU >= tau and
              caption similarity >= sigma (exact repeats are the special case)
  stall       consecutive events with the same caption and touching spans
              (the model "walks" one caption along the timeline)

Events are taken in EMISSION order (the order the model wrote them), never
re-sorted, because sorting hides restarts.

mode "truncate" (default) keeps everything before the first firing and drops
the rest; mode "drop" removes only the offending events and keeps scanning
(ablation: does the tail after a loop still carry signal?).
Also, if `clamp_to_duration`, spans are clipped to [0, duration] and events
starting at/after the end are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..metrics.api import tiou
from ..types import Event
from .text import similarity


@dataclass
class LoopSettings:
    mode: str = "truncate"          # truncate | drop
    restart_delta: float = 1.0      # seconds of backwards jump tolerated
    recur_tiou: float = 0.7
    recur_sim: float = 0.8
    stall_sim: float = 0.9
    stall_gap: float = 1.0          # seconds between consecutive same-caption events
    stall_min_run: int = 3          # >= this many in a row counts as a stall
    clamp_to_duration: bool = True
    similarity: str = "jaccard"


def _fires(e: Event, kept: list[Event], st: LoopSettings) -> str | None:
    if kept and e.start < kept[-1].start - st.restart_delta:
        return "restart"
    for k in kept:
        if tiou((e.start, e.end), (k.start, k.end)) >= st.recur_tiou and \
                similarity(e.text, k.text, st.similarity) >= st.recur_sim:
            return "recurrence"
    run = 1
    for k in reversed(kept):
        if similarity(e.text, k.text, st.similarity) < st.stall_sim:
            break
        run += 1
    if run >= st.stall_min_run and kept and e.start - kept[-1].end <= st.stall_gap:
        return "stall"
    return None


def detect_and_truncate(events: list[Event], st: LoopSettings,
                        duration: float | None = None) -> tuple[list[Event], dict]:
    log: dict = {"n_in": len(events), "fired": [], "cut_index": None, "clamped": 0,
                 "dropped_out_of_range": 0}
    ev = list(events)
    if st.clamp_to_duration and duration:
        out = []
        for e in ev:
            if e.start >= duration:
                log["dropped_out_of_range"] += 1
                continue
            if e.end > duration:
                log["clamped"] += 1
                e = Event(e.start, float(duration), e.text)
            out.append(e)
        ev = out
    kept: list[Event] = []
    for i in range(len(ev)):
        rule = _fires(ev[i], kept, st)
        if rule is None:
            kept.append(ev[i])
            continue
        log["fired"].append({"index": i, "rule": rule, "event": [ev[i].start, ev[i].end, ev[i].text]})
        if st.mode == "truncate":
            log["cut_index"] = i
            break
        if st.mode != "drop":
            raise ValueError(f"unknown loop mode {st.mode!r}")
    log["n_out"] = len(kept)
    return kept, log
