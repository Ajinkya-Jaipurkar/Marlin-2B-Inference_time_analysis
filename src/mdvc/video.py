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


def video_settings(cfg: dict) -> dict:
    """The one video-input spec both models get (see configs/base.yaml: video)."""
    v = cfg["video"]
    return {
        "fps": float(v["fps"]),
        "min_frames": int(v["min_frames"]),
        "max_frames": int(v["max_frames"]),
        "total_pixels": int(v["total_pixels"]),
        "min_pixels": None if v.get("min_pixels") is None else int(v["min_pixels"]),
        "cap_pixels_per_frame": bool(v.get("cap_pixels_per_frame", False)),
        "max_video_tokens": v.get("max_video_tokens"),
        "patch": 16, "merge": 2, "temporal_patch": 2,
    }


def predict_grid(duration: float, src_fps: float, height: int, width: int, vs: dict,
                 n_src_frames: int | None = None) -> dict:
    """Replicates transformers' Qwen3VLVideoProcessor (5.26) sample_frames + smart_resize.

    For bucketing and sanity checks only; every model call also logs the real
    video_grid_thw. Returns frames, frame_h/w, grid (t, h, w) in patches and the
    number of visual tokens fed to the LLM.
    """
    factor = vs["patch"] * vs["merge"]
    total = n_src_frames or int(round(duration * src_fps))
    n = int(total / src_fps * vs["fps"]) if src_fps else total
    n = min(max(n, vs["min_frames"]), vs["max_frames"], total)
    min_pixels = vs["min_pixels"] if vs["min_pixels"] is not None else 128 * 32 * 32
    max_pixels = vs["total_pixels"]
    if vs["cap_pixels_per_frame"]:
        cap = (vs["max_video_tokens"] or 768) * factor * factor
        max_pixels = max(min(cap, vs["total_pixels"] // n), int(min_pixels * 1.05)) * n
    h, w = height, width
    if h < factor or w < factor:
        sc = max(factor / h, factor / w)
        h, w = int(h * sc), int(w * sc)
    h_bar, w_bar = round(h / factor) * factor, round(w / factor) * factor
    t_bar = math.ceil(n / vs["temporal_patch"]) * vs["temporal_patch"]
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    grid = [t_bar // vs["temporal_patch"], h_bar // vs["patch"], w_bar // vs["patch"]]
    return {"frames": n, "frame_h": h_bar, "frame_w": w_bar, "grid_thw": grid,
            "visual_tokens": grid[0] * grid[1] * grid[2] // (vs["merge"] ** 2),
            "effective_fps": n / duration if duration else float("nan"),
            "seconds_per_group": vs["temporal_patch"] * duration / n if n else float("nan")}


def predicted_input(path: str | Path | None, cfg: dict) -> dict | None:
    """predict_grid for a file on disk (ffprobe), or None if it can't be probed."""
    if not path:
        return None
    try:
        p = probe(path)
        return predict_grid(p["duration"], p["fps"], int(p["height"]), int(p["width"]), video_settings(cfg))
    except Exception:
        return None


def grid_summary(thw: list[int] | None, merge: int = 2, patch: int = 16) -> dict | None:
    """Readable form of a real video_grid_thw row."""
    if not thw:
        return None
    t, h, w = thw
    return {"grid_thw": [t, h, w], "frames": 2 * t, "frame_h": h * patch, "frame_w": w * patch,
            "visual_tokens": t * h * w // merge ** 2}


def cut_window(src: str | Path, dst: str | Path, start: float, end: float,
               max_side: int | None = None) -> Path:
    """Frame-accurate re-encoded cut of [start, end] seconds, audio dropped.

    Re-encoding (not -c copy) is required: stream copy snaps to keyframes and
    would silently shift the window, corrupting every boundary we measure.
    Source resolution is kept by default: the processor spends its whole pixel
    budget on a short clip, so downscaling here would change what the model sees.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.0, end - start)
    vf = ["-vf", f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"] \
        if max_side else []
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src),
         "-t", f"{dur:.3f}", "-an", *vf, "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "18", "-pix_fmt", "yuv420p", str(dst)],
        check=True)
    return dst


def downscale(src: str | Path, dst: str | Path, short_side: int = 360, fps: float | None = 4.0,
              crf: int = 28) -> None:
    """Re-encode for storage: short side <= `short_side` (even), optional fps cap, no audio.

    Marlin samples at most 2 FPS, so a 4 FPS copy keeps every frame it can use.
    The fps filter only drops frames; sources below `fps` are left as they are.
    """
    s = short_side
    filters = [f"scale='if(lt(iw,ih),trunc(min({s},iw)/2)*2,-2)'"
               f":'if(lt(iw,ih),-2,trunc(min({s},ih)/2)*2)'"]
    if fps:
        src_fps = probe(src)["fps"]
        if src_fps and src_fps > fps:
            filters.append(f"fps={fps}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", ",".join(filters), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                    "-movflags", "+faststart", str(dst)], check=True)
