"""YouCook2 (youcookii_annotations_trainval.json).

Format: {"database": {vid: {"duration", "subset": "training"|"validation",
"recipe_type", "video_url", "annotations": [{"segment": [s, e], "id", "sentence"}]}}}
Standard DVC protocol evaluates on the 457-video validation split.
CONTAMINATION: Marlin lists YouCook2 as a training source (split unknown).
"""

from __future__ import annotations

import json

from ..types import Event, Sample


def load_youcook2(d: dict, videos: dict[str, str], durations: dict[str, float]) -> list[Sample]:
    with open(d["annotations"]) as f:
        db = json.load(f)["database"]
    split = d.get("split", "validation")
    out = []
    for vid, rec in sorted(db.items()):
        if split and rec.get("subset") != split:
            continue
        ref = [Event(float(a["segment"][0]), float(a["segment"][1]), a["sentence"].strip())
               for a in rec["annotations"]]
        ref.sort(key=lambda e: (e.start, e.end))
        out.append(Sample(
            video_id=vid, video_path=videos.get(vid),
            duration=durations.get(vid, rec.get("duration")),
            references=[ref],
            meta={"recipe_type": rec.get("recipe_type"), "url": rec.get("video_url"),
                  "subset": rec.get("subset")}))
    return out
