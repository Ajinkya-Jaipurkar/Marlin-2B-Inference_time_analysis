"""Stage 3: self-verification refinement with the model's own grounding mode.

For each event (s, e, text):
  1. window W = [s - p, e + p], p = max(pad_abs, pad_rel * (e - s)), |W| >= min_window,
     clipped to the video. The clip is cut frame-accurately at source resolution.
  2. find(W, text) -> span in clip time -> + W.start -> global span.
     The processor spreads its whole pixel budget over the window's frames,
     so each frame is seen far sharper than in the full-video caption pass,
     and at the native 2 FPS. `total_pixels` can override the budget for
     these calls only (ablation: same budget vs half budget).
  3. Accept the refined span only if the rule holds, else keep the coarse span:
       valid        parsed, non-degenerate, inside W
       agreement    valid and tIoU(refined, coarse) >= min_agreement
                    (guards against grounding a different occurrence)
       consistency  valid, and a second find() on a wider window
                    (pad x wide_factor) agrees with the first: tIoU >= min_consistency
  4. `drop_ungrounded`: drop the event when find() returns nothing parseable
     (or, with drop_on_reject, when the rule rejects). This turns verification
     into a filter for hallucinated events; off by default, an ablation.

Every decision is logged with its reason, window, raw answer and seconds.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from ..metrics.api import tiou
from ..types import Event
from ..video import cut_window


@dataclass
class VerifySettings:
    pad_abs: float = 5.0
    pad_rel: float = 0.5
    min_window: float = 8.0
    rule: str = "agreement"        # valid | agreement | consistency
    min_agreement: float = 0.1
    wide_factor: float = 2.0
    min_consistency: float = 0.5
    min_len: float = 0.5           # seconds
    drop_ungrounded: bool = False
    drop_on_reject: bool = False
    total_pixels: int | None = None
    max_events: int = 40


def window_for(s: float, e: float, dur: float, pad_abs: float, pad_rel: float,
               min_window: float, factor: float = 1.0) -> tuple[float, float]:
    pad = factor * max(pad_abs, pad_rel * (e - s))
    ws, we = max(0.0, s - pad), min(dur, e + pad)
    short = min(min_window, dur) - (we - ws)
    if short > 0:  # grow symmetrically, shifting away from the video's edges
        ws, we = ws - short / 2, we + short / 2
        if ws < 0:
            ws, we = 0.0, we - ws
        if we > dur:
            ws, we = max(0.0, ws - (we - dur)), dur
    return ws, we


class Grounder:
    """find() on a window clip, with a cache so ablations sharing an event
    (same video, span and text) pay for it once."""

    def __init__(self, model, st: VerifySettings, clip_root: str | Path | None = None):
        self.model, self.st = model, st
        self.cache: dict = {}
        self.clip_root = Path(clip_root) if clip_root else Path(tempfile.mkdtemp(prefix="mdvc_clips_"))
        self.seconds = 0.0
        self.calls = 0

    def ground(self, video_id: str, video_path: str, duration: float, ev: Event,
               factor: float = 1.0) -> dict:
        st = self.st
        ws, we = window_for(ev.start, ev.end, duration, st.pad_abs, st.pad_rel, st.min_window, factor)
        key = (video_id, round(ws, 3), round(we, 3), ev.text)
        if key in self.cache:
            return {**self.cache[key], "cached": True}
        clip = self.clip_root / video_id / f"{len(self.cache):05d}.mp4"
        t0 = time.perf_counter()
        cut_window(video_path, clip, ws, we)
        override = getattr(self.model, "video_override", None)
        ctx = override(total_pixels=st.total_pixels) if (override and st.total_pixels) else nullcontext()
        with ctx:
            out = self.model.find(str(clip), ev.text)
        dt = time.perf_counter() - t0
        clip.unlink(missing_ok=True)
        span = None
        if out.span is not None:
            a, b = out.span
            span = (min(max(ws + a, ws), we), min(max(ws + b, ws), we))
        res = {"window": [ws, we], "span": span, "format_ok": out.format_ok, "raw": out.raw,
               "seconds": dt, "find_seconds": out.profile.wall_s,
               "peak_reserved_mb": out.profile.peak_reserved_mb, "cached": False}
        self.cache[key] = res
        self.seconds += dt
        self.calls += 1
        return res

    def cleanup(self) -> None:
        shutil.rmtree(self.clip_root, ignore_errors=True)


def verify_events(events: list[Event], *, video_id: str, video_path: str, duration: float,
                  grounder: Grounder) -> tuple[list[Event], dict]:
    st = grounder.st
    log: dict = {"n_in": len(events), "decisions": [], "seconds": 0.0, "calls": 0}
    t_before, c_before = grounder.seconds, grounder.calls
    out: list[Event] = []
    for i, ev in enumerate(events):
        if i >= st.max_events:
            out.append(ev)
            log["decisions"].append({"index": i, "decision": "skipped_max_events"})
            continue
        g = grounder.ground(video_id, video_path, duration, ev)
        span = g["span"]
        valid = span is not None and span[1] - span[0] >= st.min_len
        reason = "accepted"
        extra = {}
        cost = g["seconds"]
        if not valid:
            reason = "unparsed" if span is None else "degenerate"
        elif st.rule == "agreement":
            agree = tiou(span, (ev.start, ev.end))
            extra["agreement"] = agree
            if agree < st.min_agreement:
                reason = "disagrees_with_caption"
        elif st.rule == "consistency":
            g2 = grounder.ground(video_id, video_path, duration, ev, factor=st.wide_factor)
            cost += g2["seconds"]
            cons = tiou(span, g2["span"]) if g2["span"] else 0.0
            extra.update(consistency=cons, wide_window=g2["window"], wide_span=g2["span"])
            if cons < st.min_consistency:
                reason = "inconsistent"
        elif st.rule != "valid":
            raise ValueError(f"unknown verify rule {st.rule!r}")

        if reason == "accepted":
            out.append(Event(span[0], span[1], ev.text))
            decision = "refined"
        elif (reason == "unparsed" and st.drop_ungrounded) or (reason != "unparsed" and st.drop_on_reject):
            decision = "dropped"
        else:
            out.append(ev)
            decision = "kept_coarse"
        log["decisions"].append({"index": i, "decision": decision, "reason": reason,
                                 "coarse": [ev.start, ev.end], "refined": span, "window": g["window"],
                                 "raw": g["raw"], "cached": g["cached"], "seconds": cost, **extra})
    # standalone cost: what this stage would cost without the cross-ablation cache
    log["seconds_standalone"] = sum(d.get("seconds", 0.0) for d in log["decisions"])
    log["seconds"] = grounder.seconds - t_before
    log["calls"] = grounder.calls - c_before
    log["n_out"] = len(out)
    return out, log
