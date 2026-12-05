"""HT-Step (Afouras et al., NeurIPS 2023 D&B), step-level held-out set.

Source: github.com/facebookresearch/htstep (annotations CC-BY-NC 4.0), files
data/annotations.json, data/taxonomy.csv, data/video_splits.json. Videos are
HowTo100M YouTube videos (keys of annotations.json are YouTube ids).

annotations.json = {youtube_id: {"subset", "duration", "activity", "variation",
"annotations": [{"segment": [s, e], "partial": "Full Match"|"Partial Match", "id": k}]}}
where k indexes taxonomy.csv `global_step_index`; the reference caption is the
wikiHow step `headline` (about 9 words, YouCook2-like step sentences).
Only train and val_seen carry labels publicly (test sets are on EvalAI), so we
evaluate on val_seen. One reference set per video. References cover only the
article steps found in the video, like YouCook2's annotated steps.

Overlap checked 2026-12-05: val_seen shares 0 videos with COIN and with
ActivityNet v1.3 (both in Marlin's training data); YouCook2 overlap is checked by
scripts/fetch_htstep.py against your local YouCook2 annotation file.
"""

from __future__ import annotations

import csv
import json

from ..types import Event, Sample


def read_taxonomy(path: str) -> dict[int, str]:
    with open(path, newline="") as f:
        return {int(r["global_step_index"]): " ".join(r["headline"].split()) for r in csv.DictReader(f)}


def to_events(rec: dict, tax: dict[int, str], match: str = "all") -> list[Event]:
    out = []
    for a in rec.get("annotations") or []:
        if match == "full" and a.get("partial") != "Full Match":
            continue
        s, e = (float(x) for x in a["segment"])
        text = tax.get(int(a["id"]), "")
        if e > s and text:
            out.append(Event(s, e, text))
    return sorted(out, key=lambda x: (x.start, x.end))


def load_htstep(d: dict, videos: dict[str, str], durations: dict[str, float]) -> list[Sample]:
    with open(d["annotations"]) as f:
        db = json.load(f)
    tax = read_taxonomy(d["taxonomy"])
    split = d.get("split", "val_seen")
    out = []
    for vid, rec in sorted(db.items()):
        if rec.get("subset") != split:
            continue
        ref = to_events(rec, tax, d.get("match", "all"))
        if not ref:
            continue
        dur = durations.get(vid, rec.get("duration"))
        out.append(Sample(video_id=vid, video_path=videos.get(vid),
                          duration=float(dur) if dur is not None else None, references=[ref],
                          meta={"activity": rec.get("activity"), "annotated_duration": rec.get("duration")}))
    return out
