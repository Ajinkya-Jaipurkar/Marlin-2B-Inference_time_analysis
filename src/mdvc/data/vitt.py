"""ViTT (Video Timeline Tags, Huang et al. 2020).

ViTT-annotations.json holds one record per annotation set (JSON lines, or a JSON
list; both accepted): {"id": <YouTube-8M id>, "annotations": [{"timestamp": ms,
"tag": str}, ...]}. Videos in dev/test have 2-3 sets; we keep each set as a
separate reference (evaluated like ActivityNet's val_1/val_2).

Tags mark segment *starts*. Following Vid2Seq, segment i spans
[t_i, t_{i+1}] and the last one ends at the video duration, so durations are
required (from durations_file or ffprobe on the downloaded video).

`id` is a YouTube-8M pseudo-id; resolve it to a YouTube id with
scripts/resolve_yt8m_ids.py. Name downloaded files <yt8m_id>.mp4.

AVAILABILITY (checked 2026-12-04): the official GCS links in the ViTT README
return AccessDenied to anonymous requests. A third-party copy exists on
Hugging Face (datasets/WHB139426/vitt); verify it against the paper's counts
(test: 1,094 videos) before use.
"""

from __future__ import annotations

import json
from collections import defaultdict

from ..types import Event, Sample


def _read_records(path: str) -> list[dict]:
    with open(path) as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def tags_to_events(tags: list[dict], duration: float | None) -> list[Event]:
    pts = sorted(((float(t["timestamp"]) / 1000.0, str(t["tag"]).strip().lower())
                  for t in tags), key=lambda x: x[0])
    events = []
    for i, (t, tag) in enumerate(pts):
        end = pts[i + 1][0] if i + 1 < len(pts) else duration
        if end is None or end <= t:
            continue
        events.append(Event(t, end, tag))
    return events


def load_vitt(d: dict, videos: dict[str, str], durations: dict[str, float]) -> list[Sample]:
    groups: dict[str, list[list[dict]]] = defaultdict(list)
    for rec in _read_records(d["annotations"]):
        if rec.get("annotations"):
            groups[rec["id"]].append(rec["annotations"])
    out = []
    for vid in sorted(groups):
        path = videos.get(vid)
        dur = durations.get(vid)
        if dur is None and path:
            from ..video import probe

            dur = probe(path)["duration"]
        refs = [tags_to_events(tags, dur) for tags in groups[vid]]
        refs = [r for r in refs if r]
        if not refs:
            continue
        out.append(Sample(video_id=vid, video_path=path, duration=dur, references=refs,
                          meta={"n_annotation_sets": len(refs)}))
    return out
