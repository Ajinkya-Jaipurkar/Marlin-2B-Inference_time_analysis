"""Get ViTT annotations + a downscaled video subset from the third-party HF mirror.

Why: the official ViTT files (storage.googleapis.com/video-timeline-tags/*) return
AccessDenied (checked 2026-12-04), and YouTube blocks most datacenter IPs
(Kaggle/Colab) with "Sign in to confirm you're not a bot". The HF dataset
`WHB139426/vitt` (third party, no card, uploaded ~Nov 2026) holds
ViTT-annotations.json (5.03 MB) and four zips (chunk_1..4.zip, ~120 GB total).
We never download whole zips: remotezip reads the central directory and then
only the members we need via HTTP range requests.

NOTHING about this mirror is verified yet. Step 1 (`audit`) checks it:
  * annotation counts vs the paper/README (8,169 videos, 12,461 sets, 5,840
    single-annotated, 276 with >3 sets, 7.1 segments/video, 2.97 words/tag);
  * which zip members exist, their naming, and how many ViTT ids have a video.
Read audit.json before using anything else.

  pip install remotezip huggingface_hub          # (or: uv sync --extra vitt)
  python scripts/fetch_vitt_hf.py audit --root /kaggle/working/vitt
  python scripts/fetch_vitt_hf.py fetch --root /kaggle/working/vitt --split multi --n 300 --seed 0
  # -> <root>/videos/<id>.mp4 (short side <= 360, no audio), <root>/ids_multi_n300_s0.txt,
  #    <root>/durations.json ; then configs/kaggle_vitt.yaml

Respect the dataset licence (ViTT annotations: CC BY 4.0 per Google's release;
the videos are YouTube content, do not redistribute them).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mdvc.data.vitt import group_sets, read_records, split_ids  # noqa: E402

REPO = "WHB139426/vitt"
REVISION = "main"  # pin to a commit sha once audited (audit.json records it)
OFFICIAL = "https://storage.googleapis.com/video-timeline-tags"
PAPER = {  # Huang et al. 2020 + official README. Vid2Seq used 5,476/1,102/1,094 after YouTube losses.
    "n_videos": 8169, "n_sets": 12461, "single_annotated": 5840, "more_than_3_sets": 276,
    "segments_per_video_mean": 7.1, "segments_max": 19, "words_per_tag_mean": 2.97,
    "segments_total_reported": 88455, "unique_tags": 56027,
}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v"}


def hf_url(name: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"


def http_status(url: str) -> int | str:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def get_annotations(root: Path) -> Path:
    p = root / "ViTT-annotations.json"
    if not p.exists():
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(REPO, "ViTT-annotations.json", repo_type="dataset", revision=REVISION)
        shutil.copy(src, p)
    return p


def annotation_stats(records: list[dict]) -> dict:
    raw = collections.defaultdict(list)
    for r in records:
        raw[r["id"]].append(r.get("annotations") or [])
    groups = group_sets(records)
    sets = [a for v in groups.values() for a in v]
    tags = [str(t["tag"]).strip() for a in sets for t in a]
    words = [len(t.split()) for t in tags]
    last = sorted(max(t["timestamp"] for t in a) / 1000 for a in sets)
    return {
        "n_records": len(records),
        "n_videos": len(raw),
        "n_videos_with_segments": len(groups),
        "n_empty_records": sum(1 for v in raw.values() for a in v if not a),
        "nonempty_sets_per_video": dict(sorted(collections.Counter(len(v) for v in groups.values()).items())),
        "split_rule_counts": {s: len(split_ids(groups, s)) for s in ("train", "multi", "inter_annotator")},
        "n_segments": len(tags),
        "segments_per_set_mean": round(st.mean(len(a) for a in sets), 3),
        "segments_per_set_max": max(len(a) for a in sets),
        "words_per_tag_mean": round(st.mean(words), 3),
        "words_per_tag_max": max(words),
        "unique_tags_lowercased": len({" ".join(t.lower().split()) for t in tags}),
        "last_tag_time_s": {"median": round(st.median(last), 1),
                            "p95": round(last[int(0.95 * (len(last) - 1))], 1), "max": round(last[-1], 1)},
        "example_ids": sorted(groups)[:5],
    }


def zip_index(root: Path, chunks=(1, 2, 3, 4)) -> dict:
    """{stem: [chunk, member_name, size_bytes]} from the zips' central directories."""
    cache = root / "zip_index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from remotezip import RemoteZip

    idx = {}
    for i in chunks:
        with RemoteZip(hf_url(f"chunk_{i}.zip")) as z:
            for info in z.infolist():
                p = Path(info.filename)
                if not info.is_dir() and p.suffix.lower() in VIDEO_EXTS:
                    idx.setdefault(p.stem, [i, info.filename, info.file_size])
    cache.write_text(json.dumps(idx))
    return idx


def cmd_audit(a) -> None:
    root = Path(a.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    rep: dict = {"official_links": {f: http_status(f"{OFFICIAL}/{f}") for f in
                                    ("ViTT-annotations.json", "train_id.txt", "dev_id.txt", "test_id.txt")}}
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
        rep["hf_commit"] = info.sha
        rep["hf_files"] = {s.rfilename: s.size for s in info.siblings}
    except Exception as e:  # noqa: BLE001
        rep["hf_info_error"] = repr(e)
    ann = get_annotations(root)
    rep["annotations_sha256"] = hashlib.sha256(ann.read_bytes()).hexdigest()
    records = read_records(str(ann))
    rep["annotations"] = annotation_stats(records)
    rep["paper_reference"] = PAPER
    groups = group_sets(records)
    if not a.skip_zips:
        idx = zip_index(root)
        stems = set(idx)
        sizes = [v[2] for v in idx.values()]
        rep["zips"] = {
            "n_video_members": len(idx),
            "members_per_chunk": dict(collections.Counter(v[0] for v in idx.values())),
            "example_members": [v[1] for v in list(idx.values())[:5]],
            "size_mb_median": round(st.median(sizes) / 1e6, 2) if sizes else None,
            "ids_with_video": {s: len(stems & set(split_ids(groups, s)))
                               for s in ("train", "multi", "inter_annotator")},
            "members_not_matching_any_id": len(stems - set(groups)),
        }
    out = root / "audit.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f"\nwrote {out}. Compare 'annotations' with 'paper_reference' before using the mirror.")


def downscale(src: Path, dst: Path, short_side: int, crf: int) -> None:
    s = short_side
    vf = (f"scale='if(lt(iw,ih),trunc(min({s},iw)/2)*2,-2)'"
          f":'if(lt(iw,ih),-2,trunc(min({s},ih)/2)*2)'")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf, "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-movflags", "+faststart",
                    str(dst)], check=True)


def probe_duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(p)], check=True, capture_output=True, text=True)
    return float(out.stdout.strip())


def cmd_fetch(a) -> None:
    from remotezip import RemoteZip

    root = Path(a.root).expanduser()
    vdir = root / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    groups = group_sets(read_records(str(get_annotations(root))))
    idx = zip_index(root)
    pool = [k for k in split_ids(groups, a.split) if k in idx]
    if not pool:
        sys.exit("no annotated ids found in the zips; run `audit` and check the member naming")
    rng = random.Random(a.seed)
    ids = sorted(rng.sample(pool, min(a.n, len(pool)))) if a.n else pool
    ids_file = root / f"ids_{a.split}_n{len(ids)}_s{a.seed}.txt"
    ids_file.write_text("\n".join(ids) + "\n")
    dur_path = root / "durations.json"
    durations = json.loads(dur_path.read_text()) if dur_path.exists() else {}
    failed = []
    by_chunk = collections.defaultdict(list)
    for k in ids:
        if not (vdir / f"{k}.mp4").exists():
            by_chunk[idx[k][0]].append(k)
    for chunk, keys in sorted(by_chunk.items()):
        with RemoteZip(hf_url(f"chunk_{chunk}.zip")) as z, tempfile.TemporaryDirectory() as tmp:
            for n, k in enumerate(keys):
                try:
                    member = idx[k][1]
                    z.extract(member, tmp)
                    src = Path(tmp) / member
                    downscale(src, vdir / f"{k}.mp4", a.short_side, a.crf)
                    durations[k] = round(probe_duration(vdir / f"{k}.mp4"), 3)
                    src.unlink()
                except Exception as e:  # noqa: BLE001
                    failed.append(k)
                    print(f"[fail] {k}: {e!r}", flush=True)
                if n % 20 == 0:
                    dur_path.write_text(json.dumps(durations, indent=0))
                    print(f"chunk {chunk}: {n + 1}/{len(keys)}", flush=True)
    for k in ids:
        p = vdir / f"{k}.mp4"
        if k not in durations and p.exists():
            durations[k] = round(probe_duration(p), 3)
    dur_path.write_text(json.dumps(durations, indent=0))
    (root / "failed.txt").write_text("\n".join(failed))
    have = [k for k in ids if (vdir / f"{k}.mp4").exists()]
    gb = sum((vdir / f"{k}.mp4").stat().st_size for k in have) / 1e9
    d = [durations[k] for k in have if k in durations]
    print(json.dumps({"ids_file": str(ids_file), "requested": len(ids), "have": len(have),
                      "failed": len(failed), "disk_gb": round(gb, 2),
                      "duration_s": {"median": round(st.median(d), 1), "min": round(min(d), 1),
                                     "max": round(max(d), 1)} if d else None}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--root", required=True)
    p.add_argument("--skip-zips", action="store_true", help="annotation stats only")
    p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("fetch")
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="multi", choices=["multi", "train", "inter_annotator", "all"])
    p.add_argument("--n", type=int, default=300, help="random sample size (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--short-side", type=int, default=360)
    p.add_argument("--crf", type=int, default=28)
    p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
