"""Build the HT-Step val_seen evaluation subset on the laptop (YouTube needs a home IP).

  uv run python scripts/fetch_htstep.py --root data/htstep \
      --youcook2 data/youcook2/youcookii_annotations_trainval.json --n 200

1. downloads annotations.json, taxonomy.csv, video_splits.json from
   github.com/facebookresearch/htstep at a pinned commit (CC-BY-NC 4.0);
2. drops val_seen videos that are also in YouCook2 (if --youcook2 is given);
3. walks val_seen in a seeded random order and downloads with yt-dlp (<=360p)
   until --n videos are on disk (deleted/private videos are skipped and listed);
4. writes ids_val_seen_n<N>_s<seed>.txt (frozen evaluation list), durations.json
   (ffprobe of the files), fetch_manifest.json (counts, failures, overlap).

Respect YouTube's terms and the dataset licence; do not redistribute videos.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.video import probe  # noqa: E402

COMMIT = "cca1deabf1be0794af51b9d172ba3498007c8878"   # facebookresearch/htstep main, 2026-12-05
FILES = ("annotations.json", "taxonomy.csv", "video_splits.json")


def fetch_annotations(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dst = root / f
        if not dst.exists():
            url = f"https://raw.githubusercontent.com/facebookresearch/htstep/{COMMIT}/data/{f}"
            urllib.request.urlretrieve(url, dst)
            print(f"downloaded {f} ({dst.stat().st_size / 1e6:.1f} MB)")


def candidates(db: dict, split: str, seed: int, exclude: set[str]) -> list[str]:
    ids = sorted(k for k, v in db.items() if v.get("subset") == split and v.get("annotations") and k not in exclude)
    random.Random(seed).shuffle(ids)
    return ids


def yt_download(vid: str, out: Path) -> bool:
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                        "bv*[height<=360][ext=mp4]/b[height<=360]/bv*+ba/b", "--merge-output-format", "mp4",
                        "-o", str(out / f"{vid}.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"])
    return r.returncode == 0 and (out / f"{vid}.mp4").exists()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/htstep")
    ap.add_argument("--split", default="val_seen")
    ap.add_argument("--n", type=int, default=200, help="videos to have on disk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--youcook2", default=None, help="YouCook2 annotation JSON: exclude shared videos")
    ap.add_argument("--no-download", action="store_true", help="annotations + overlap report only")
    a = ap.parse_args(argv)
    root = Path(a.root)
    fetch_annotations(root)
    db = json.loads((root / "annotations.json").read_text())
    overlap = {}
    exclude: set[str] = set()
    if a.youcook2:
        yc = set(json.loads(Path(a.youcook2).expanduser().read_text())["database"])
        split_ids = {k for k, v in db.items() if v.get("subset") == a.split}
        exclude = split_ids & yc
        overlap["youcook2"] = sorted(exclude)
    cand = candidates(db, a.split, a.seed, exclude)
    print(f"{a.split}: {len(cand)} candidates after excluding {len(exclude)} YouCook2 videos")
    man = {"commit": COMMIT, "split": a.split, "seed": a.seed, "n_target": a.n, "n_candidates": len(cand),
           "overlap_excluded": overlap, "overlap_checked_offline": {"coin": 0, "activitynet_v1.3": 0}}
    if a.no_download:
        print(json.dumps(man, indent=1))
        return man
    vdir = root / "videos"
    vdir.mkdir(exist_ok=True)
    have, failed = [], []
    for vid in cand:
        if len(have) >= a.n:
            break
        if (vdir / f"{vid}.mp4").exists() or yt_download(vid, vdir):
            have.append(vid)
            if len(have) % 10 == 0:
                print(f"{len(have)}/{a.n} (failed so far {len(failed)})", flush=True)
        else:
            failed.append(vid)
    durations = {k: round(probe(vdir / f"{k}.mp4")["duration"], 3) for k in have}
    (root / "durations.json").write_text(json.dumps(durations, indent=0))
    ids_file = root / f"ids_{a.split}_n{a.n}_s{a.seed}.txt"
    ids_file.write_text("\n".join(sorted(have)) + "\n")
    man.update(have=len(have), tried=len(have) + len(failed), failed=failed, ids_file=str(ids_file),
               survival=round(len(have) / max(len(have) + len(failed), 1), 3))
    (root / "fetch_manifest.json").write_text(json.dumps(man, indent=1))
    print(f"have {len(have)} of {a.n}; tried {len(have) + len(failed)} (survival {man['survival']}); ids -> {ids_file}")
    return man


if __name__ == "__main__":
    main()
