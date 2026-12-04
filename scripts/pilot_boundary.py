"""Pilot: are Marlin's caption-mode boundaries worse than its own find-mode
boundaries on a local, densely sampled window? Does the gap grow with length?

For each video:
  1. coarse  = caption(full video)            (or reuse a baseline run: --coarse-from)
  2. for each coarse event (s, e, text):
       window  = [s - pad, e + pad], pad = max(pad_abs, pad_rel * (e - s)), >= min_window
       local   = find(window clip, text) + window start
         The processor's pixel budget is spread over far fewer frames in a
         window, so each frame is seen at much higher resolution (and at 2 FPS
         even for videos > 384 s). Both are logged per event (input_full,
         input_window) so the gain can be attributed.
       global  = find(full video, text)                      # control: same text, no window
  3. systems written to predictions.jsonl (same captions, different boundaries):
       caption            coarse boundaries
       find_global        global find span (fallback: coarse span if find fails)
       find_local         local find span  (fallback: coarse span if find fails)
  4. evaluate_run() scores every system (SODA_c, CIDEr, METEOR, P/R, failures),
     and pilot_summary.json reports the paired per-event tIoU-to-GT gain with
     bootstrap CIs, overall and per eval.duration_buckets bucket.

Decision rule (pre-register it): the hypothesis survives if find_local improves
mean best-tIoU-to-GT over caption with a CI excluding 0 on the longer buckets
(>= 120 s, where per-frame resolution has dropped most), and does not hurt the
< 60 s bucket. If not, fall back to the frame-sampling study.

Example:
  python scripts/pilot_boundary.py --config configs/pilot.yaml --set data.limit=30
  python scripts/pilot_boundary.py --config configs/pilot.yaml \
      --coarse-from runs/local/baseline-XXXX/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.config import load_config  # noqa: E402


def window_for(s: float, e: float, dur: float, pc: dict) -> tuple[float, float]:
    pad = max(pc["window_pad_abs"], pc["window_pad_rel"] * (e - s))
    ws, we = max(0.0, s - pad), min(dur, e + pad)
    short = pc["min_window"] - (we - ws)
    if short > 0:  # grow symmetrically, then clamp
        ws, we = max(0.0, ws - short / 2), min(dur, we + short / 2)
    return ws, we


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--coarse-from", default=None,
                    help="predictions.jsonl of a Marlin baseline run to reuse coarse captions")
    args = ap.parse_args(argv)
    from mdvc.cli import JAVA_HELP, java_available

    if not java_available():
        raise SystemExit(JAVA_HELP)

    cfg = load_config(args.config, args.overrides)

    from mdvc.cli import evaluate_run
    from mdvc.data import load_samples
    from mdvc.metrics.api import tiou
    from mdvc.models import load_model
    from mdvc.runio import JsonlWriter, make_run_dir, read_jsonl, write_manifest
    from mdvc.types import Event
    from mdvc.video import cut_window, predicted_input

    pc = cfg["pilot"]
    samples = load_samples(cfg)
    run_dir = make_run_dir(cfg, args.run_dir)
    model = load_model(cfg)
    write_manifest(run_dir, cfg, {"video_processor": getattr(model, "processor_defaults", None),
                                  "video_settings": getattr(model, "video", None),
                                  "n_samples": len(samples),
                                  "coarse_from": args.coarse_from,
                                  "video_ids": [s.video_id for s in samples]})
    clip_dir = Path(pc.get("clip_dir") or run_dir / "clips")
    pred_w = JsonlWriter(run_dir / "predictions.jsonl")
    ev_w = JsonlWriter(run_dir / "pilot_events.jsonl")
    done = pred_w.done_ids()

    coarse_cache = {}
    if args.coarse_from:
        for r in read_jsonl(args.coarse_from):
            if r.get("caption"):
                coarse_cache[r["video_id"]] = r

    from tqdm import tqdm

    for s in tqdm([s for s in samples if s.video_id not in done], desc="pilot"):
        rec = {"video_id": s.video_id, "duration": s.duration,
               "video_input_pred": predicted_input(s.video_path, cfg),
               "systems": {}, "caption": None, "error": None, "cost_s": {}}
        try:
            if s.video_id in coarse_cache:
                rec["caption"] = coarse_cache[s.video_id]["caption"]
                rec["cost_s"]["caption_reused"] = True
            else:
                rec["caption"] = model.caption(s.video_path).to_json()
            rec["cost_s"]["caption"] = rec["caption"]["profile"]["wall_s"]
            events = [Event(e["start"], e["end"], e["text"]) for e in rec["caption"]["events"]]
            events = events[: pc["max_events_per_video"]]
            sys_caption, sys_global, sys_local = [], [], []
            t_local = t_global = t_cut = 0.0
            for i, ev in enumerate(events):
                ws, we = window_for(ev.start, ev.end, s.duration, pc)
                clip = clip_dir / s.video_id / f"{i:03d}.mp4"
                t0 = time.perf_counter()
                cut_window(s.video_path, clip, ws, we)
                t_cut += time.perf_counter() - t0
                input_window = predicted_input(clip, cfg)
                loc = model.find(str(clip), ev.text)
                t_local += loc.profile.wall_s
                loc_abs = None
                if loc.span is not None:
                    a, b = loc.span
                    loc_abs = (min(max(ws + a, ws), we), min(max(ws + b, ws), we))
                glob = None
                if pc.get("run_global_find", True):
                    glob = model.find(s.video_path, ev.text)
                    t_global += glob.profile.wall_s
                cap_span = (ev.start, ev.end)
                loc_span = loc_abs if loc_abs and loc_abs[1] > loc_abs[0] else cap_span
                glob_span = glob.span if glob and glob.span and glob.span[1] > glob.span[0] else cap_span
                sys_caption.append([*cap_span, ev.text])
                sys_local.append([*loc_span, ev.text])
                sys_global.append([*glob_span, ev.text])

                def best(span):
                    return max((tiou(span, (r.start, r.end)) for ref in s.references for r in ref),
                               default=0.0)

                ev_w.write({
                    "video_id": s.video_id, "duration": s.duration, "event_idx": i, "text": ev.text,
                    "caption_span": cap_span, "window": [ws, we],
                    "input_full": rec["video_input_pred"], "input_window": input_window,
                    "local_span": loc_abs, "local_ok": loc.format_ok, "local_raw": loc.raw,
                    "global_span": glob.span if glob else None,
                    "global_ok": glob.format_ok if glob else None,
                    "global_raw": glob.raw if glob else None,
                    "agree_caption_local": tiou(cap_span, loc_abs) if loc_abs else None,
                    "agree_caption_global": tiou(cap_span, glob.span) if glob and glob.span else None,
                    "best_gt_tiou": {"caption": best(cap_span), "find_local": best(loc_span),
                                     "find_global": best(glob_span)},
                    "profile_local": loc.profile.__dict__,
                    "profile_global": glob.profile.__dict__ if glob else None,
                })
                if not pc.get("keep_clips"):
                    clip.unlink(missing_ok=True)
            rec["systems"] = {"caption": sys_caption, "find_local": sys_local}
            if pc.get("run_global_find", True):
                rec["systems"]["find_global"] = sys_global
            rec["cost_s"].update(find_local=t_local, find_global=t_global, ffmpeg_cut=t_cut)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        pred_w.write(rec)
        if not pc.get("keep_clips"):
            shutil.rmtree(clip_dir / s.video_id, ignore_errors=True)

    evaluate_run(run_dir, cfg)
    summary = summarise(run_dir, cfg)
    print(json.dumps(summary, indent=2))


def summarise(run_dir: Path, cfg: dict) -> dict:
    from mdvc.runio import read_jsonl

    rows = read_jsonl(run_dir / "pilot_events.jsonl")
    rng = np.random.default_rng(cfg["run"].get("seed", 0))
    edges = cfg["eval"]["duration_buckets"]

    def paired(sub, a, b):
        """Video-clustered bootstrap of mean(best_tiou[a] - best_tiou[b])."""
        if not sub:
            return {"n_events": 0}
        by_vid: dict = {}
        for r in sub:
            by_vid.setdefault(r["video_id"], []).append(r["best_gt_tiou"][a] - r["best_gt_tiou"][b])
        vids = list(by_vid)
        diffs = np.concatenate([by_vid[v] for v in vids])
        boots = []
        for _ in range(cfg["eval"].get("bootstrap", 1000)):
            pick = rng.integers(0, len(vids), len(vids))
            boots.append(np.concatenate([by_vid[vids[i]] for i in pick]).mean())
        return {"n_events": int(len(diffs)), "n_videos": len(vids), "mean_gain": float(diffs.mean()),
                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "frac_improved": float((diffs > 0).mean()), "frac_worse": float((diffs < 0).mean())}

    def mean_of(sub, key):
        vals = [r[key]["frame_h"] * r[key]["frame_w"] for r in sub if r.get(key)]
        return float(np.mean(vals)) if vals else None

    groups = [("all", rows)] + [
        (f"[{lo:g},{hi:g})s", [r for r in rows if lo <= r["duration"] < hi])
        for lo, hi in zip(edges[:-1], edges[1:])]
    out = {"duration_buckets": edges}
    for name, sub in groups:
        out[name] = {
            "find_local_vs_caption": paired(sub, "find_local", "caption"),
            "find_global_vs_caption": paired(sub, "find_global", "caption"),
            "find_local_vs_global": paired(sub, "find_local", "find_global"),
            "local_parse_rate": float(np.mean([bool(r["local_ok"]) for r in sub])) if sub else None,
            "mean_pixels_per_frame": {"full_video": mean_of(sub, "input_full"),
                                      "window": mean_of(sub, "input_window")},
            "mean_best_tiou": {k: float(np.mean([r["best_gt_tiou"][k] for r in sub])) if sub else None
                               for k in ("caption", "find_local", "find_global")},
        }
    with open(run_dir / "pilot_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
