"""Output parsers for Marlin-style dense captions and grounding answers.

These re-implement the rules described for Marlin's own parser (decimal seconds,
optional s/sec/seconds, drop end<=start and empty text, no mm:ss) so that the
Qwen control is parsed identically and so we can COUNT what gets dropped.
Marlin's native parse is stored alongside for cross-checking; if the two
disagree on a video, trust neither and look at `raw`.

Two-line events: a timestamp line with no text ("<0.0 - 17.0>") takes the next
non-empty, non-event line as its description. Qwen3.5-2B (the control) writes
events this way; strict one-line parsing dropped them all. Marlin writes one
line per event, so its parse is unchanged.
"""

from __future__ import annotations

import re

from .types import Event

_NUM = r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?"
EVENT_RE = re.compile(rf"^\s*(?:[-*•]\s*)?<\s*{_NUM}\s*-\s*{_NUM}\s*>\s*:?\s*(.*?)\s*$", re.I)
# Lines that *look* like events but the strict parser rejects (e.g. mm:ss, [a-b]).
EVENTISH_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?[<\[(]?\s*\d[\d:.]*\s*(?:s|sec|seconds)?\s*(?:-|–|to)\s*\d", re.I)
FIND_RE = re.compile(rf"from\s+{_NUM}\s+to\s+{_NUM}", re.I)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_thinking(text: str) -> str:
    """Remove a leading <think> block or a bare leading <think>/</think> token."""
    text = THINK_RE.sub("", text, count=1)
    text = re.sub(r"^\s*</?think>\s*", "", text)
    return text.strip()


def parse_caption(text: str) -> tuple[str, list[Event], list[str], int]:
    """Return (scene, events, dropped_event_like_lines, n_nonempty_lines)."""
    text = strip_thinking(text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    events: list[Event] = []
    dropped: list[str] = []
    scene_lines: list[str] = []
    seen_event = False
    pending: tuple[float, float, str] | None = None   # timestamp line waiting for its text
    for ln in lines:
        m = EVENT_RE.match(ln)
        if pending is not None and not m and not EVENTISH_RE.match(ln) \
                and not ln.strip().lower().startswith(("scene:", "events:")):
            s, e, _ = pending
            pending = None
            events.append(Event(s, e, ln.strip()))
            continue
        if pending is not None:
            dropped.append(pending[2])
            pending = None
        if m:
            seen_event = True
            s, e, desc = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            if e <= s:
                dropped.append(ln)
                continue
            if not desc:
                pending = (s, e, ln)
                continue
            events.append(Event(s, e, desc))
            continue
        if EVENTISH_RE.match(ln):
            dropped.append(ln)
            continue
        header = ln.strip().lower()
        if header.startswith("scene:"):
            rest = ln.split(":", 1)[1].strip()
            if rest:
                scene_lines.append(rest)
            continue
        if header.startswith("events:"):
            continue
        if not seen_event:
            # Scene = "Scene:" block, or any prose before the first event.
            scene_lines.append(ln.strip())
    if pending is not None:
        dropped.append(pending[2])
    return " ".join(scene_lines).strip(), events, dropped, len(lines)


def parse_find(text: str) -> tuple[tuple[float, float] | None, bool]:
    text = strip_thinking(text)
    m = FIND_RE.search(text)
    if not m:
        return None, False
    s, e = float(m.group(1)), float(m.group(2))
    if e < s:
        return (e, s), False
    return (s, e), True
