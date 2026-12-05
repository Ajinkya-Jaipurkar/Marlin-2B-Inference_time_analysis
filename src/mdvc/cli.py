"""Entry points: `mdvc-run` (dense captioning baseline) and `mdvc-eval`.

predictions.jsonl, one line per video:
  {"video_id", "duration", "video_input_pred" (mdvc.video.predict_grid),
   "systems": {<system name>: [[start, end, text], ...]},
   "caption": CaptionOutput as dict (raw text, dropped lines, profile incl. the
              real video_input: grid_thw, frames, frame_h/w, visual_tokens),
   "error": str | null}
The pilot writes the same shape with several systems per video, so one
evaluator covers baselines and pilot variants.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from .config import load_config


def _common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="profile YAML, e.g. configs/local.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   help="dotted override, repeatable: --set video.max_frames=128")
    p.add_argument("--run-dir", default=None, help="reuse/resume an existing run dir")
    p.add_argument("--shard", default=None,
                   help="i/n: process only shard i of n (e.g. 0/2 and 1/2 on two GPUs, same --run-dir)")


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec!r}")
    return i, n


def shard_samples(samples: list, shard: tuple[int, int] | None) -> list:
    """Deterministic round-robin over the (already ordered) sample list."""
    if shard is None:
        return samples
    i, n = shard
    return [s for k, s in enumerate(samples) if k % n == i]


def predictions_path(run_dir: Path, shard: tuple[int, int] | None, stem: str = "predictions") -> Path:
    return run_dir / (f"{stem}.jsonl" if shard is None else f"{stem}.shard{shard[0]}of{shard[1]}.jsonl")


def read_predictions(run_dir: Path, stem: str = "predictions") -> dict[str, dict]:
    """All predictions*.jsonl in a run dir (shards included); later lines win,
    and a successful record is never replaced by a failed retry."""
    from .runio import read_jsonl

    recs: dict[str, dict] = {}
    for path in sorted(Path(run_dir).glob(f"{stem}*.jsonl")):
        for r in read_jsonl(path):
            old = recs.get(r["video_id"])
            if old is not None and not old.get("error") and r.get("error"):
                continue
            recs[r["video_id"]] = r
    return recs


def call_with_nan_fallback(model, fn, *args):
    """Run fn(*args); on NaNDetected reload once in model.nan_fallback_dtype and retry.
    Returns (result, note)."""
    from .models.hf_video_lm import NaNDetected

    try:
        return fn(*args), None
    except NaNDetected:
        fb = model.cfg["model"].get("nan_fallback_dtype")
        if not fb or str(getattr(model, "dtype", "")).endswith(fb):
            raise
        print(f"[model] NaN detected; reloading in {fb} for the rest of the run")
        model.load_weights(fb)
        return fn(*args), f"nan_fallback:{fb}"


def _oom_types():
    try:
        import torch

        return (torch.cuda.OutOfMemoryError,)
    except Exception:  # pragma: no cover
        return ()


def _empty_cache():
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


JAVA_HELP = (
    "Java was not found on PATH. Scoring needs it: METEOR and the PTB tokenizer in "
    "pycocoevalcap run as Java programs, and SODA_c is METEOR-based.\n"
    "  Ubuntu:  sudo apt install default-jre-headless\n"
    "  Kaggle:  apt-get install -y default-jre-headless\n"
    "Then score an existing run with:  uv run python scripts/evaluate.py --run-dir <run dir>")


def java_available() -> bool:
    import shutil
    import subprocess

    if shutil.which("java") is None:
        return False
    try:
        subprocess.run(["java", "-version"], capture_output=True, check=True, timeout=30)
        return True
    except Exception:
        return False


def run_main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Run dense captioning over a dataset.")
    _common_args(p)
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args(argv)
    if not args.no_eval and not java_available():
        # Fail before spending GPU time, not after inference.
        raise SystemExit(JAVA_HELP + "\nOr run inference now and score later: add --no-eval.")

    cfg = load_config(args.config, args.overrides)

    from .data import load_samples
    from .models import load_model
    from .runio import JsonlWriter, make_run_dir, write_manifest
    from .video import predicted_input

    shard = parse_shard(args.shard)
    all_samples = load_samples(cfg)
    samples = shard_samples(all_samples, shard)
    run_dir = make_run_dir(cfg, args.run_dir)
    model = load_model(cfg)
    write_manifest(run_dir, cfg, {"video_processor": getattr(model, "processor_defaults", None),
                                  "video_settings": getattr(model, "video", None),
                                  "load": getattr(model, "load_notes", None),
                                  "n_samples": len(all_samples), "shard": args.shard,
                                  "video_ids": [s.video_id for s in all_samples]},
                   name="manifest.json" if shard is None else f"manifest.shard{shard[0]}of{shard[1]}.json")
    writer = JsonlWriter(predictions_path(run_dir, shard))
    done = writer.done_ids() if cfg["run"].get("resume", True) else set()
    todo = [s for s in samples if s.video_id not in done]
    print(f"[run] {run_dir}  shard {args.shard or '-'}  videos: {len(samples)}, {len(todo)} to do")

    system = cfg["model"]["name"]
    from tqdm import tqdm

    for s in tqdm(todo, desc=system):
        rec = {"video_id": s.video_id, "duration": s.duration,
               "video_input_pred": predicted_input(s.video_path, cfg),
               "systems": {}, "caption": None, "error": None}
        try:
            out, note = call_with_nan_fallback(model, model.caption, s.video_path)
            if note:
                rec["note"] = note
            rec["caption"] = out.to_json()
            rec["systems"][system] = [[e.start, e.end, e.text] for e in out.events]
        except _oom_types() as e:
            rec["error"] = f"OOM: {e}"
            _empty_cache()
        except Exception as e:  # keep going; the record says what failed
            rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
        writer.write(rec)

    if not args.no_eval and shard is None:
        evaluate_run(run_dir, cfg)
    elif shard is not None:
        print(f"[run] shard done. When all shards finish: scripts/evaluate.py --run-dir {run_dir}")
    return run_dir


def evaluate_run(run_dir: Path, cfg: dict) -> dict:
    from .data import load_samples
    from .failures import Thresholds, analyse_video, write_annotation_csv, write_jsonl
    from .metrics.api import aggregate, aggregate_by_duration, evaluate_videos
    from .types import Event

    recs = read_predictions(run_dir)
    # scoring needs references and durations, not the video files
    samples = [s for s in load_samples(cfg, require_video=False) if s.video_id in recs]
    systems = sorted({k for r in recs.values() for k in (r.get("systems") or {})})
    e = cfg["eval"]
    report: dict = {"n_videos": len(samples), "n_errors": sum(bool(r.get("error")) for r in recs.values()),
                    "n_baseline_errors": sum(bool(r.get("baseline_error")) for r in recs.values()),
                    "systems": {}}
    fail_path = run_dir / "failures.jsonl"
    fail_path.unlink(missing_ok=True)
    all_findings = []
    for sysname in systems:
        preds = {vid: [Event(*x) for x in (r.get("systems") or {}).get(sysname, [])]
                 for vid, r in recs.items()}
        per_video = evaluate_videos(preds, samples, e["tiou_thresholds"], e.get("soda", True),
                                    seed=cfg["run"].get("seed", 0))
        with open(run_dir / f"per_video.{sysname}.jsonl", "w") as f:
            for row in per_video:
                f.write(json.dumps(row, default=float) + "\n")
        report["systems"][sysname] = {
            "overall": aggregate(per_video, bootstrap=e.get("bootstrap", 1000)),
            "by_duration": aggregate_by_duration(per_video, e["duration_buckets"],
                                                 bootstrap=e.get("bootstrap", 1000)),
            "mean_pred_events": sum(len(x) for x in preds.values()) / max(len(preds), 1),
        }
        th = Thresholds()
        for s in samples:
            r = recs[s.video_id]
            cap = r.get("caption") or {}
            for k, ref in enumerate(s.references, start=1):
                f = analyse_video(preds.get(s.video_id, []), ref, video_id=s.video_id,
                                  duration=s.duration,
                                  effective_fps=(r.get("video_input_pred") or {}).get("effective_fps"),
                                  caption_meta=cap if k == 1 else None, th=th, ref_set=k)
                for x in f:
                    x.system, x.run = sysname, run_dir.name
                all_findings.extend(f)
    write_jsonl(all_findings, fail_path, mode="w")
    write_annotation_csv(all_findings, run_dir / "annotate.csv")
    counts: dict = {}
    for x in all_findings:
        counts.setdefault(x.system, {}).setdefault(x.category, 0)
        counts[x.system][x.category] += 1
    report["failure_counts"] = counts
    ref_counts = [len(s.references[0]) for s in samples]
    report["mean_ref_events"] = sum(ref_counts) / max(len(ref_counts), 1)
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    _print_table(report)
    return report


def _print_table(report: dict) -> None:
    cols = ["SODA_c", "CIDER", "METEOR", "Precision_Mean", "Recall_Mean"]
    print(f"\n{'system':<24}" + "".join(f"{c:>16}" for c in cols) + f"{'F1':>8}{'N':>6}")
    for name, r in report["systems"].items():
        o = r["overall"]
        if not o.get("n_videos"):
            continue
        cells = "".join(f"{100 * o[c]['mean']:>9.2f} ±{50 * (o[c]['ci95'][1] - o[c]['ci95'][0]):>5.2f}"
                        for c in cols)
        print(f"{name:<24}{cells}{100 * o['F1_of_means']:>8.2f}{o['n_videos']:>6}")
    print("(x100; ± is half-width of the bootstrap 95% CI)\n")
    bad = report.get("n_errors", 0) + report.get("n_baseline_errors", 0)
    if bad:
        print(f"WARNING: {bad} of {report.get('n_videos')} videos failed (error or baseline_error) and score 0; "
              "these numbers are NOT valid results. See failures in predictions*.jsonl.\n")


def eval_main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="(Re-)evaluate a run directory.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args(argv)
    if not java_available():
        raise SystemExit(JAVA_HELP)
    run_dir = Path(args.run_dir)
    cfg = load_config(run_dir / "config.resolved.yaml", args.overrides)
    return evaluate_run(run_dir, cfg)


if __name__ == "__main__":
    run_main()
