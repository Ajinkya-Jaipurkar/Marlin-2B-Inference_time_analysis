"""Download videos with yt-dlp at <=360p (the video processor downsizes long videos further anyway).

Input: JSON {local_id: youtube_id_or_url}. Files land as <video_dir>/<local_id>.mp4,
which is what the loaders look for. Failures (deleted/private videos) go to
failed.txt; report the exact video-ID list you evaluated on.

  # YouCook2 validation
  python scripts/download_videos.py --youcook2 ~/data/youcook2/youcookii_annotations_trainval.json \
      --split validation --video-dir ~/data/youcook2/videos
  # ViTT (after resolve_yt8m_ids.py; residential IP only, datacenter IPs get "confirm you are not a bot")
  python scripts/download_videos.py --map ~/data/vitt/test_yt.json --video-dir ~/data/vitt/videos

yt-dlp is a project dependency and runs as `python -m yt_dlp` from this venv.
YouTube downloads also need a JavaScript runtime on PATH (deno recommended:
`curl -fsSL https://deno.land/install.sh | sh`) and ffmpeg for merging.
Respect YouTube's terms and the datasets' licences; do not redistribute videos.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", help="JSON {local_id: youtube id or url}")
    ap.add_argument("--youcook2", help="YouCook2 annotation JSON (uses video_url)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.youcook2:
        db = json.load(open(Path(a.youcook2).expanduser()))["database"]
        items = {k: v["video_url"] for k, v in db.items() if v.get("subset") == a.split}
    else:
        items = json.load(open(Path(a.map).expanduser()))
    items = {k: v for k, v in sorted(items.items()) if v}
    if a.limit:
        items = dict(list(items.items())[: a.limit])
    out = Path(a.video_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for k, v in items.items():
        if (out / f"{k}.mp4").exists():
            continue
        url = v if v.startswith("http") else f"https://www.youtube.com/watch?v={v}"
        r = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                            "bv*[height<=360][ext=mp4]/b[height<=360]/bv*+ba/b",
                            "--merge-output-format", "mp4", "-o", str(out / f"{k}.%(ext)s"), url])
        if r.returncode != 0:
            failed.append(k)
    (out / "failed.txt").write_text("\n".join(failed))
    print(f"ok {len(items) - len(failed)}/{len(items)}; failures in {out / 'failed.txt'}")


if __name__ == "__main__":
    main()
