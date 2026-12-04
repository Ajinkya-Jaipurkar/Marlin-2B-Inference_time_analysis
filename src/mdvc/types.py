"""Plain data records shared across models, datasets, metrics and logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Event:
    start: float
    end: float
    text: str

    def as_list(self) -> list[float]:
        return [float(self.start), float(self.end)]


@dataclass
class Sample:
    """One evaluation video. `references` holds 1+ annotation sets (ViTT test and
    ActivityNet val have several; YouCook2 has one)."""

    video_id: str
    video_path: str | None
    duration: float | None
    references: list[list[Event]]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Profile:
    wall_s: float = 0.0
    peak_alloc_mb: float | None = None
    peak_reserved_mb: float | None = None
    nvml_used_mb: float | None = None      # device-wide, includes other processes
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaptionOutput:
    raw: str
    scene: str
    events: list[Event]
    n_lines: int
    n_dropped: int              # event-looking lines the parser rejected
    dropped_lines: list[str]
    hit_token_limit: bool
    n_output_tokens: int | None
    profile: Profile
    native: dict[str, Any] | None = None   # Marlin's own parsed dict, for cross-checking

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class FindOutput:
    raw: str
    span: tuple[float, float] | None
    format_ok: bool
    profile: Profile

    def to_json(self) -> dict:
        return asdict(self)
