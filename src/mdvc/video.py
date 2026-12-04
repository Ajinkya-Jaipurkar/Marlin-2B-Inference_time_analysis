"""ffprobe / ffmpeg helpers. Requires ffmpeg on PATH."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path


def probe(path: str | Path) -> dict:
    """Duration (s), fps, width, height of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "duration": float(d.get("format", {}).get("duration") or "nan"),
        "fps": fps,
        "width": st.get("width"),
        "height": st.get("height"),
    }


def sampled_frames(duration: float, fps: float, min_frames: int, max_frames: int) -> int:
    """Frame count qwen-vl-utils' smart_nframes picks (FRAME_FACTOR=2).

    Approximation of the library logic for logging/analysis only. Log the real
    count with scripts/inspect_marlin.py before relying on it.
    """
    n = duration * fps
    n = min(max(n, min_frames), max_frames)
    n = max(2, int(round(n / 2) * 2))
    return n


def effective_fps(duration: float, fps: float, min_frames: int, max_frames: int) -> float:
    if not duration or math.isnan(duration):
        return float("nan")
    return sampled_frames(duration, fps, min_frames, max_frames) / duration


def cut_window(src: str | Path, dst: str | Path, start: float, end: float,
               max_side: int = 640) -> Path:
    """Frame-accurate re-encoded cut of [start, end] seconds, audio dropped.

    Re-encoding (not -c copy) is required: stream copy snaps to keyframes and
    would silently shift the window, corrupting every boundary we measure.
    Downscaled so the longer side <= max_side (Marlin resizes to ~448x448 anyway).
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.0, end - start)
    vf = f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src),
         "-t", f"{dur:.3f}", "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-pix_fmt", "yuv420p", str(dst)],
        check=True)
    return dst
