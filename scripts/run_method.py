"""Apply the training-free method's stages to a cached baseline run.

Reads a baseline run (predictions*.jsonl from scripts/run_baseline.py), applies
each requested stage combination to every video's raw events, and writes a new
run dir whose predictions.jsonl holds one system per combination, plus "raw".
The usual evaluator then scores them all side by side (metrics.json,
per_video.<system>.jsonl, failures.jsonl).

Only combinations containing `verify` need the GPU; the model is loaded only
then. find() results are cached per (video, window, caption), so e.g.
"loops+verify" and "loops+merge+verify" pay once for events they share.
Extra GPU seconds per video and combination are logged under "cost_s":
"standalone" is what the combination costs on its own (use this in the paper),
"new_this_combo" is what it added given the cache.

  # CPU-only ablation of the cheap stages
  uv run python scripts/run_method.py --config configs/local.yaml \
      --baseline runs/local/baseline-<stamp> --ablate "loops,merge,loops+merge"
  # full method, plus its ablations
  uv run python scripts/run_method.py --config configs/local.yaml \
      --baseline runs/local/baseline-<stamp> \
      --ablate "loops,loops+merge,loops+merge+verify,loops+verify"
  # Qwen control: same stages, Qwen's own find()
  uv run python scripts/run_method.py --config configs/qwen_control.yaml \
      --baseline runs/local/qwen_control-<stamp> --ablate "loops+merge+verify"

Data paths (annotations, video_dir, ...) are taken from the baseline run's
config.resolved.yaml, so the method is scored on exactly the baseline's
videos; any --set data.X=... on this command line wins.
Tune thresholds with --set method.merge.tau=... on a DEV split only.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import (JAVA_HELP, call_with_nan_fallback, java_available, parse_shard,  # noqa: E402
                      predictions_path, read_predictions, shard_samples)
from mdvc.config import load_config  # noqa: E402


def inherit_data_from_baseline(cfg: dict, baseline: Path, overrides: list[str]) -> None:
    """Score against the same data the baseline used: take its resolved `data:`
    section, except keys the user overrides on this command line."""
    import yaml

    run_dir = baseline if baseline.is_dir() else baseline.parent
    resolved = run_dir / "config.resolved.yaml"
    if not resolved.exists():
        return
    base_data = (yaml.safe_load(resolved.read_text()) or {}).get("data") or {}
    explicit = {o.split("=", 1)[0].strip()[len("data."):] for o in overrides if o.startswith("data.")}
    for k, v in base_data.items():
        if k not in explicit:
            cfg["data"][k] = v


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--baseline", required=True, help="baseline run dir (or one predictions .jsonl)")
    ap.add_argument("--ablate", default="loops+merge+verify",
                    help="comma-separated stage combos, each 'a+b+c' in order of application")
    ap.add_argument("--source-system", default=None,
                    help="system in the baseline to start from (default: the only one)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    shard = parse_shard(args.shard)
    if not args.no_eval and shard is None and not java_available():
        raise SystemExit(JAVA_HELP + "\nOr add --no-eval and score later.")

    cfg = load_config(args.config, args.overrides)
    cfg["run"]["name"] = cfg["run"].get("name", "method") + "_method"
    inherit_data_from_baseline(cfg, Path(args.baseline), args.overrides)

    from mdvc.cli import evaluate_run
    from mdvc.data import load_samples
    from mdvc.method.pipeline import apply_stages, parse_stages, settings_from_cfg
    from mdvc.method.verify import Grounder
    from mdvc.runio import JsonlWriter, make_run_dir, read_jsonl, write_manifest
    from mdvc.types import Event

    combos = {c.strip(): parse_stages(c.strip()) for c in args.ablate.split(",") if c.strip()}
    settings = settings_from_cfg(cfg)
    base_path = Path(args.baseline)
    if base_path.is_dir():
        base = read_predictions(base_path)
    else:
        base = {r["video_id"]: r for r in read_jsonl(base_path)}
    # videos are only needed for verify's find() calls; scoring and CPU stages work without them
    needs_video = any("verify" in st for st in combos.values())
    samples = shard_samples([s for s in load_samples(cfg, require_video=needs_video) if s.video_id in base],
                            shard)
    run_dir = make_run_dir(cfg, args.run_dir)
    needs_gpu = any("verify" in st for st in combos.values())
    model = None
    if needs_gpu:
        from mdvc.models import load_model

        model = load_model(cfg)
    write_manifest(run_dir, cfg, {
        "baseline": str(base_path), "combos": combos, "n_samples": len(samples),
        "method_settings": {k: v.__dict__ for k, v in settings.items()},
        "video_settings": getattr(model, "video", None), "load": getattr(model, "load_notes", None),
        "video_ids": [s.video_id for s in samples], "shard": args.shard},
        name="manifest.json" if shard is None else f"manifest.shard{shard[0]}of{shard[1]}.json")
    writer = JsonlWriter(predictions_path(run_dir, shard))
    done = writer.done_ids()
    # a video whose baseline failed is redone once the baseline has it (baseline retried)
    done -= {vid for vid, b in base.items() if b.get("error")}
    clip_root = cfg["pilot"].get("clip_dir") or (run_dir / "clips")

    from tqdm import tqdm

    for s in tqdm([s for s in samples if s.video_id not in done], desc="method"):
        b = base[s.video_id]
        systems = b.get("systems") or {}
        src = args.source_system or (next(iter(systems)) if len(systems) == 1 else None)
        rec = {"video_id": s.video_id, "duration": s.duration, "systems": {}, "caption": b.get("caption"),
               "video_input_pred": b.get("video_input_pred"), "method_log": {}, "cost_s": {},
               "baseline_error": b.get("error"), "error": None}
        if src is None and systems:
            rec["error"] = f"several systems in baseline {sorted(systems)}; pass --source-system"
            writer.write(rec)
            continue
        # Emission order matters for loop detection: prefer the caption's own event list.
        cap_events = ((b.get("caption") or {}).get("events")) or []
        raw = [Event(e["start"], e["end"], e["text"]) for e in cap_events] or \
              [Event(*x) for x in systems.get(src, [])]
        rec["systems"]["raw"] = [[e.start, e.end, e.text] for e in raw]
        grounder = Grounder(model, settings["verify"], Path(clip_root) / s.video_id) if needs_gpu else None
        try:
            for name, stages in combos.items():
                before = grounder.seconds if grounder else 0.0
                if grounder and "verify" in stages:
                    out, logs = call_with_nan_fallback(
                        model, lambda: apply_stages(raw, stages, settings, video_id=s.video_id,
                                                    video_path=s.video_path, duration=s.duration,
                                                    grounder=grounder))[0]
                else:
                    out, logs = apply_stages(raw, stages, settings, video_id=s.video_id,
                                             video_path=s.video_path, duration=s.duration)
                rec["systems"][name] = [[e.start, e.end, e.text] for e in out]
                rec["method_log"][name] = logs
                rec["cost_s"][name] = {
                    "standalone": sum(lg.get("seconds_standalone", 0.0) for lg in logs),
                    "new_this_combo": (grounder.seconds - before) if grounder else 0.0}
            if grounder:
                rec["cost_s"]["find_calls_total"] = grounder.calls
                rec["cost_s"]["find_seconds_total"] = grounder.seconds
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            if grounder:
                grounder.cleanup()
        writer.write(rec)

    if not args.no_eval and shard is None:
        evaluate_run(run_dir, cfg)
    return run_dir


if __name__ == "__main__":
    main()
