"""Dataset dispatch, video lookup, duration resolution and filtering."""

from __future__ import annotations

import json
from pathlib import Path

from ..types import Sample


def index_videos(video_dir: str | None, exts: list[str]) -> dict[str, str]:
    """Map stem -> path, searching recursively (YouCook2 nests by split/recipe)."""
    if not video_dir or not Path(video_dir).exists():
        return {}
    idx = {}
    for ext in exts:
        for p in Path(video_dir).rglob(f"*.{ext}"):
            idx.setdefault(p.stem, str(p))
    return idx


def _read_ids(path: str | None) -> list[str] | None:
    if not path:
        return None
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_samples(cfg: dict, require_video: bool = True) -> list[Sample]:
    d = cfg["data"]
    name = d["dataset"]
    if name == "youcook2":
        from .youcook2 import load_youcook2 as loader
    elif name == "vitt":
        from .vitt import load_vitt as loader
    elif name == "vidchapters":
        from .vidchapters import load_vidchapters as loader
    elif name == "htstep":
        from .htstep import load_htstep as loader
    else:
        raise ValueError(f"unknown dataset {name!r}")

    videos = index_videos(d.get("video_dir"), d.get("video_exts", ["mp4"]))
    durations = {}
    if d.get("durations_file"):
        with open(d["durations_file"]) as f:
            durations = {k: float(v) for k, v in json.load(f).items()}
    samples = loader(d, videos, durations)

    ids = _read_ids(d.get("ids_file"))
    if ids is not None:
        by_id = {s.video_id: s for s in samples}
        samples = [by_id[i] for i in ids if i in by_id]

    missing = [s.video_id for s in samples if not s.video_path]
    if require_video:
        samples = [s for s in samples if s.video_path]

    # Fill durations from the file itself when the annotation lacks them.
    for s in samples:
        if s.duration is None and s.video_path:
            from ..video import probe

            s.duration = probe(s.video_path)["duration"]
            s.meta["duration_source"] = "ffprobe"

    lo, hi = d.get("min_duration"), d.get("max_duration")
    if lo is not None:
        samples = [s for s in samples if s.duration is not None and s.duration >= lo]
    if hi is not None:
        samples = [s for s in samples if s.duration is not None and s.duration <= hi]
    if d.get("limit"):
        samples = samples[: int(d["limit"])]
    if missing:
        print(f"[data] {len(missing)} annotated videos have no local file "
              f"(deleted from YouTube or not downloaded). Report the exact N used.")
    return samples
