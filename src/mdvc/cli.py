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

    samples = load_samples(cfg)
    run_dir = make_run_dir(cfg, args.run_dir)
    model = load_model(cfg)
    write_manifest(run_dir, cfg, {"video_processor": getattr(model, "processor_defaults", None),
                                  "video_settings": getattr(model, "video", None),
                                  "n_samples": len(samples),
                                  "video_ids": [s.video_id for s in samples]})
    writer = JsonlWriter(run_dir / "predictions.jsonl")
    done = writer.done_ids() if cfg["run"].get("resume", True) else set()
    todo = [s for s in samples if s.video_id not in done]
    print(f"[run] {run_dir}  videos: {len(samples)} total, {len(todo)} to do")

    system = cfg["model"]["name"]
    from tqdm import tqdm

    for s in tqdm(todo, desc=system):
        rec = {"video_id": s.video_id, "duration": s.duration,
               "video_input_pred": predicted_input(s.video_path, cfg),
               "systems": {}, "caption": None, "error": None}
        try:
            out = model.caption(s.video_path)
            rec["caption"] = out.to_json()
            rec["systems"][system] = [[e.start, e.end, e.text] for e in out.events]
        except _oom_types() as e:
            rec["error"] = f"OOM: {e}"
            _empty_cache()
        except Exception as e:  # keep going; the record says what failed
            rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
        writer.write(rec)

    if not args.no_eval:
        evaluate_run(run_dir, cfg)
    return run_dir


def evaluate_run(run_dir: Path, cfg: dict) -> dict:
    from .data import load_samples
    from .failures import Thresholds, analyse_video, write_annotation_csv, write_jsonl
    from .metrics.api import aggregate, aggregate_by_duration, evaluate_videos
    from .runio import read_jsonl
    from .types import Event

    recs = {r["video_id"]: r for r in read_jsonl(run_dir / "predictions.jsonl")}
    samples = [s for s in load_samples(cfg) if s.video_id in recs]
    systems = sorted({k for r in recs.values() for k in (r.get("systems") or {})})
    e = cfg["eval"]
    report: dict = {"n_videos": len(samples), "n_errors": sum(bool(r.get("error")) for r in recs.values()),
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
