"""Apply an ordered subset of stages to one video's events."""

from __future__ import annotations

from dataclasses import fields

from ..types import Event
from .loops import LoopSettings, detect_and_truncate
from .merge import MergeSettings, merge_events
from .verify import Grounder, VerifySettings, verify_events

STAGES = ("loops", "merge", "verify")


def _settings(cls, d: dict | None):
    d = d or {}
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**d)


def settings_from_cfg(cfg: dict) -> dict:
    m = cfg.get("method", {})
    return {"loops": _settings(LoopSettings, m.get("loops")),
            "merge": _settings(MergeSettings, m.get("merge")),
            "verify": _settings(VerifySettings, m.get("verify"))}


def parse_stages(spec: str) -> list[str]:
    """'loops+merge+verify' -> ['loops', 'merge', 'verify']; 'raw' -> []."""
    if spec in ("", "raw", "none"):
        return []
    names = [x.strip() for x in spec.split("+") if x.strip()]
    bad = [n for n in names if n not in STAGES]
    if bad:
        raise ValueError(f"unknown stage(s) {bad}; choose from {STAGES}")
    return names


def apply_stages(events: list[Event], stages: list[str], settings: dict, *,
                 video_id: str = "", video_path: str | None = None, duration: float | None = None,
                 grounder: Grounder | None = None) -> tuple[list[Event], list[dict]]:
    logs = []
    ev = list(events)
    for name in stages:
        if name == "loops":
            ev, log = detect_and_truncate(ev, settings["loops"], duration)
        elif name == "merge":
            ev, log = merge_events(ev, settings["merge"])
        elif name == "verify":
            if grounder is None or video_path is None or duration is None:
                raise ValueError("verify needs a grounder, video_path and duration")
            ev, log = verify_events(ev, video_id=video_id, video_path=video_path,
                                    duration=duration, grounder=grounder)
        else:
            raise ValueError(name)
        logs.append({"stage": name, **log})
    return ev, logs
