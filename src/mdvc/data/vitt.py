"""ViTT (Video Timeline Tags, Huang et al. 2020, arXiv 2011.11760).

ViTT-annotations.json holds one record per annotation set (JSON lines, or a JSON
list; both accepted): {"id": <YouTube-8M id>, "annotations": [{"timestamp": ms,
"tag": str}, ...]}. Videos in dev/test have 2-3 sets; we keep each set as a
separate reference (evaluated like ActivityNet's val_1/val_2).

Tags mark segment *starts*. Following Vid2Seq, segment i spans
[t_i, t_{i+1}] and the last one ends at the video duration, so durations are
required (from durations_file or ffprobe on the downloaded video).

Splits (`data.split`):
  * with `data.ids_file` (official dev_id.txt / test_id.txt, or our own frozen
    sample): only those ids, in that order. `split` is then just a label.
  * `multi` (no ids file): videos with 2-3 non-empty sets, i.e. dev U test.
    The README's rule is "train = videos with one set; videos with 2 or 3 sets
    randomly split into dev and test; videos with >3 sets excluded". The random
    dev/test assignment is only in the official id files (not downloadable as
    of 2026-12-04). For a training-free method dev U test is held out as a whole.
  * `train` (1 set), `inter_annotator` (>3 sets), `all`.

Tag normalisation follows the paper: lower-case, and with
`data.standardize_tags: true` map the paraphrases of the top tags to one form
(paper Table 6: intro / outro / result groups).

`id` is a YouTube-8M pseudo-id. Videos: YouTube via scripts/resolve_yt8m_ids.py +
scripts/download_videos.py (residential IP). Name files <yt8m_id>.mp4.

AVAILABILITY (2026-12-04): the official annotation file is AccessDenied and the
only full third-party mirror (HF WHB139426/vitt) was deleted the same day. Only
train-split derivatives survive (TimeIT, TRACE), with YouTube ids and one
reference per video. This loader is kept for when the official file is obtained
(e.g. from the authors); VidChapters-7M is the primary held-out set.
"""

from __future__ import annotations

import json
from collections import defaultdict

from ..types import Event, Sample

# Paper Table 6 (as summarised in our notes; check against the PDF before citing).
TAG_SYNONYMS = {
    "introduction": "intro", "opening": "intro",
    "closing": "outro", "closure": "outro", "conclusion": "outro", "ending": "outro",
    "end of video": "outro", "video closing": "outro",
    "finished result": "result", "final result": "result", "results": "result",
}

SPLITS = ("multi", "train", "inter_annotator", "all")


def read_records(path: str) -> list[dict]:
    with open(path) as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


_read_records = read_records  # backwards-compatible name


def normalize_tag(tag: str, standardize: bool = False) -> str:
    t = " ".join(str(tag).strip().lower().split())
    return TAG_SYNONYMS.get(t, t) if standardize else t


def tags_to_events(tags: list[dict], duration: float | None, standardize: bool = False) -> list[Event]:
    pts = sorted(((float(t["timestamp"]) / 1000.0, normalize_tag(t["tag"], standardize))
                  for t in tags), key=lambda x: x[0])
    events = []
    for i, (t, tag) in enumerate(pts):
        end = pts[i + 1][0] if i + 1 < len(pts) else duration
        if end is None or end <= t:
            continue
        events.append(Event(t, end, tag))
    return events


def group_sets(records: list[dict]) -> dict[str, list[list[dict]]]:
    """id -> list of non-empty annotation sets."""
    groups: dict[str, list[list[dict]]] = defaultdict(list)
    for rec in records:
        if rec.get("annotations"):
            groups[rec["id"]].append(rec["annotations"])
    return dict(groups)


def split_ids(groups: dict[str, list], split: str) -> list[str]:
    n = {k: len(v) for k, v in groups.items()}
    if split == "multi":
        keep = [k for k, c in n.items() if 2 <= c <= 3]
    elif split == "train":
        keep = [k for k, c in n.items() if c == 1]
    elif split == "inter_annotator":
        keep = [k for k, c in n.items() if c > 3]
    elif split == "all":
        keep = list(n)
    else:
        raise ValueError(f"ViTT split {split!r} needs data.ids_file (official ids are not "
                         f"downloadable); without one use one of {SPLITS}")
    return sorted(keep)


def load_vitt(d: dict, videos: dict[str, str], durations: dict[str, float]) -> list[Sample]:
    groups = group_sets(read_records(d["annotations"]))
    standardize = bool(d.get("standardize_tags", False))
    # With an ids_file, base.load_samples restricts and orders afterwards.
    ids = sorted(groups) if d.get("ids_file") else split_ids(groups, d.get("split") or "multi")
    out = []
    for vid in ids:
        path = videos.get(vid)
        dur = durations.get(vid)
        if dur is None and path:
            from ..video import probe

            dur = probe(path)["duration"]
        refs = [tags_to_events(tags, dur, standardize) for tags in groups[vid]]
        refs = [r for r in refs if r]
        if not refs:
            continue
        out.append(Sample(video_id=vid, video_path=path, duration=dur, references=refs,
                          meta={"n_annotation_sets": len(refs)}))
    return out
