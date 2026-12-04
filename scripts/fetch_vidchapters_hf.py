"""VidChapters-7M test: annotations + a downscaled, duration-stratified video subset.

Source: Chapter-Llama's Hugging Face release `datasets/lucas-ventura/chapter-llama`
(MIT). It hosts the chapter annotations per subset and the raw test videos as
videos/<id[:2]>/<id>.mp4, so no YouTube download is needed (YouTube blocks most
datacenter IPs). Third-party mirrors disappear (the ViTT one did): run `fetch`
once, then save the output folder as a private Kaggle Dataset.

  pip install huggingface_hub                    # (or: uv sync --extra data)
  python scripts/fetch_vidchapters_hf.py audit --root /kaggle/working/vidchapters
  python scripts/fetch_vidchapters_hf.py fetch --root /kaggle/working/vidchapters \
      --buckets 0,120,300,600,900 --per-bucket 50 --seed 0
  # -> videos/<id>.mp4 (<=360p, <=4 FPS, no audio), ids_<tag>.txt, durations.json, fetch_manifest.json

Default buckets: (0,120] (120,300] (300,600] (600,900] s, 50 each = 200 videos,
all from Chapter-Llama's `test` subset. Bucket 1 is the control where Marlin
sees the whole video at its native rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mdvc.data.vidchapters import chapters_to_events  # noqa: E402

REPO = "lucas-ventura/chapter-llama"
REVISION = "main"   # fetch_manifest.json records the resolved commit; pin it in the paper
REFERENCE = {       # for comparison only; sources in docs/eval_datasets.md
    "official_test_videos_vidchapters_paper": "8.2K",
    "chapter_llama_test_all": "8.1k",
    "chapter_llama_test_by_duration": {"short_<15min": 4891, "medium_15-30": 1736, "long_30-60": 892},
    "whole_dataset_means_vidchapters_paper": {"duration_s": 1354, "chapters": 8.3, "words_per_title": 5.4},
}


def api():
    from huggingface_hub import HfApi

    return HfApi()


def download(filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION,
                                local_dir=str(local_dir)))


def get_annotations(root: Path, subset: str) -> Path:
    p = root / f"chapters_{subset}.json"
    if not p.exists():
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(download(f"docs/subset_data/chapters/chapters_{subset}.json", Path(tmp)), p)
    return p


def video_file(vid: str) -> str:
    return f"videos/{vid[:2]}/{vid}.mp4"


def available(vids: list[str]) -> set[str]:
    """Which of these ids have a video file in the HF repo (batched path lookups)."""
    have = set()
    a = api()
    for i in range(0, len(vids), 200):
        chunk = vids[i:i + 200]
        infos = a.get_paths_info(REPO, [video_file(v) for v in chunk], repo_type="dataset", revision=REVISION)
        have |= {Path(x.path).stem for x in infos}
    return have


def bucket_of(dur: float, edges: list[float]) -> int | None:
    for i in range(len(edges) - 1):
        if edges[i] < dur <= edges[i + 1]:
            return i
    return None


def annotation_stats(db: dict) -> dict:
    with_ch = {k: v for k, v in db.items() if v.get("chapters")}
    durs = sorted(float(v["duration"]) for v in with_ch.values() if v.get("duration"))
    evs = [chapters_to_events(v["chapters"], float(v["duration"])) for v in with_ch.values()
           if v.get("duration")]
    words = [len(e.text.split()) for ev in evs for e in ev]
    edges = [0, 120, 300, 600, 900, 1800, 3600, float("inf")]
    hist = collections.Counter(bucket_of(d, edges) for d in durs)
    return {
        "n_videos": len(db), "n_with_chapters": len(with_ch),
        "duration_s": {"median": round(st.median(durs), 1), "mean": round(st.mean(durs), 1),
                       "min": round(durs[0], 1), "max": round(durs[-1], 1)},
        "duration_hist": {f"({edges[i]},{edges[i + 1]}]": hist.get(i, 0) for i in range(len(edges) - 1)},
        "chapters_per_video_mean": round(st.mean(len(e) for e in evs), 2),
        "words_per_title_mean": round(st.mean(words), 2),
    }


def cmd_audit(a) -> None:
    root = Path(a.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    db = json.loads(get_annotations(root, a.subset).read_text())
    rep = {"repo": REPO, "revision": api().dataset_info(REPO, revision=REVISION).sha, "subset": a.subset,
           "annotations": annotation_stats(db), "reference": REFERENCE}
    ids = sorted(k for k, v in db.items() if v.get("chapters"))
    sample = random.Random(0).sample(ids, min(a.check_videos, len(ids)))
    rep["video_availability_sample"] = {"checked": len(sample), "found": len(available(sample))}
    out = root / "audit.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def cmd_fetch(a) -> None:
    from mdvc.video import downscale, probe

    root = Path(a.root).expanduser()
    vdir = root / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    db = json.loads(get_annotations(root, a.subset).read_text())
    edges = [float(x) for x in a.buckets.split(",")]
    by_bucket = collections.defaultdict(list)
    for k, v in sorted(db.items()):
        if v.get("chapters") and v.get("duration") and len(v["chapters"]) >= a.min_chapters:
            b = bucket_of(float(v["duration"]), edges)
            if b is not None:
                by_bucket[b].append(k)
    rng = random.Random(a.seed)
    chosen = []
    for b in range(len(edges) - 1):
        pool = by_bucket.get(b, [])
        rng.shuffle(pool)
        # oversample, keep the first `per_bucket` that exist on HF
        cand = pool[: a.per_bucket * 2]
        have = available(cand) if cand else set()
        chosen += [k for k in cand if k in have][: a.per_bucket]
        print(f"bucket ({edges[b]},{edges[b + 1]}]: pool {len(pool)}, on HF {len(have)}/{len(cand)}, "
              f"take {min(a.per_bucket, len(have))}", flush=True)
    tag = f"{a.subset}_b{'-'.join(str(int(e)) for e in edges)}_n{a.per_bucket}_s{a.seed}"
    ids_file = root / f"ids_{tag}.txt"
    ids_file.write_text("\n".join(sorted(chosen)) + "\n")
    dur_path = root / "durations.json"
    durations = json.loads(dur_path.read_text()) if dur_path.exists() else {}
    failed = []
    for n, k in enumerate(sorted(chosen)):
        dst = vdir / f"{k}.mp4"
        if not dst.exists():
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    downscale(download(video_file(k), Path(tmp)), dst, a.short_side, a.fps, a.crf)
            except Exception as e:  # noqa: BLE001
                failed.append(k)
                print(f"[fail] {k}: {e!r}", flush=True)
                continue
        durations[k] = round(probe(dst)["duration"], 3)
        if n % 10 == 0:
            dur_path.write_text(json.dumps(durations, indent=0))
            print(f"{n + 1}/{len(chosen)}", flush=True)
    dur_path.write_text(json.dumps(durations, indent=0))
    have = [k for k in chosen if (vdir / f"{k}.mp4").exists()]
    gaps = [abs(durations[k] - float(db[k]["duration"])) for k in have if k in durations]
    man = {"repo": REPO, "revision": api().dataset_info(REPO, revision=REVISION).sha,
           "subset": a.subset, "buckets": edges, "per_bucket": a.per_bucket, "seed": a.seed,
           "min_chapters": a.min_chapters, "short_side": a.short_side, "fps": a.fps, "crf": a.crf,
           "ids_file": str(ids_file), "requested": len(chosen), "have": len(have), "failed": failed,
           "disk_gb": round(sum((vdir / f"{k}.mp4").stat().st_size for k in have) / 1e9, 2),
           "max_abs_duration_gap_s": round(max(gaps), 2) if gaps else None}
    (root / "fetch_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--root", required=True)
    p.add_argument("--subset", default="test")
    p.add_argument("--check-videos", type=int, default=200, help="random ids to check for a video file")
    p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("fetch")
    p.add_argument("--root", required=True)
    p.add_argument("--subset", default="test")
    p.add_argument("--buckets", default="0,120,300,600,900", help="duration edges in seconds")
    p.add_argument("--per-bucket", type=int, default=50)
    p.add_argument("--min-chapters", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--short-side", type=int, default=360)
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--crf", type=int, default=28)
    p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
