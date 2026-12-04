"""VidChapters-7M (Yang et al., NeurIPS 2023 D&B, arXiv 2309.13952), test split.

Source: the Chapter-Llama release (Ventura et al., CVPR 2025) on Hugging Face,
`datasets/lucas-ventura/chapter-llama` (MIT): docs/subset_data/chapters/
chapters_<subset>.json = {youtube_id: {"duration": s, "title", "description",
"channel_id", "view_count", "chapters": {"<start seconds>": "<chapter title>"}}}.
Subsets: test (official 8.1k test), s_test (<15 min), m_test (15-30), l_test (30-60).

Chapters mark segment *starts* (YouTube chapters cover the whole video), so
segment i spans [t_i, t_{i+1}] and the last ends at the video duration, as in
Chapter-Llama's `get_segments`. One reference per video.

Video title/description are kept in meta only. Never put them in a prompt:
uploaders often paste the chapter list into the description.
"""

from __future__ import annotations

import json

from ..types import Event, Sample


def chapter_time(key) -> float:
    """'137' -> 137.0; also tolerates 'MM:SS' / 'HH:MM:SS'."""
    s = str(key).strip()
    if ":" in s:
        sec = 0.0
        for part in s.split(":"):
            sec = sec * 60 + float(part)
        return sec
    return float(s)


def chapters_to_events(chapters: dict, duration: float | None) -> list[Event]:
    pts = sorted((chapter_time(k), " ".join(str(v).split())) for k, v in chapters.items())
    events = []
    for i, (t, title) in enumerate(pts):
        end = pts[i + 1][0] if i + 1 < len(pts) else duration
        if end is None or end <= t or not title:
            continue
        events.append(Event(t, end, title))
    return events


def load_vidchapters(d: dict, videos: dict[str, str], durations: dict[str, float]) -> list[Sample]:
    with open(d["annotations"]) as f:
        db = json.load(f)
    out = []
    for vid, rec in sorted(db.items()):
        if not rec.get("chapters"):
            continue
        dur = durations.get(vid, rec.get("duration"))
        dur = float(dur) if dur is not None else None
        ref = chapters_to_events(rec["chapters"], dur)
        if not ref:
            continue
        out.append(Sample(video_id=vid, video_path=videos.get(vid), duration=dur, references=[ref],
                          meta={"annotated_duration": rec.get("duration"), "title": rec.get("title")}))
    return out
