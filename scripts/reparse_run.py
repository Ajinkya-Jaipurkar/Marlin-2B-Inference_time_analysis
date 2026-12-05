"""Re-parse a finished run's raw captions with the current parser (CPU only).

Use after a parser fix: no model call, the logged `caption.raw` is parsed again.
Writes a NEW run dir (the source is never modified) with the same config and
manifest, then scores it unless --no-eval.

  uv run python scripts/reparse_run.py --src runs/kaggle/vc_qwen_base --dst runs/kaggle/vc_qwen_base_reparsed \\
      --set data.annotations=data/vidchapters/chapters_test.json --set data.video_dir=null \\
      --set data.durations_file=null --set data.ids_file=null
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import JAVA_HELP, evaluate_run, java_available, read_predictions  # noqa: E402
from mdvc.config import load_config  # noqa: E402
from mdvc.parsing import parse_caption  # noqa: E402


def reparse_record(r: dict) -> tuple[dict, int, int]:
    """Returns (new record, events before, events after) for the record's model system."""
    cap = r.get("caption")
    systems = r.get("systems") or {}
    if not cap or cap.get("raw") is None or len(systems) != 1:
        n = sum(len(v) for v in systems.values())
        return r, n, n
    name = next(iter(systems))
    before = len(systems[name])
    scene, events, dropped, n_lines = parse_caption(cap["raw"])
    r = dict(r)
    r["caption"] = {**cap, "scene": scene, "events": [{"start": e.start, "end": e.end, "text": e.text} for e in events],
                    "n_dropped": len(dropped), "dropped_lines": dropped, "n_lines": n_lines}
    r["systems"] = {name: [[e.start, e.end, e.text] for e in events]}
    r["reparsed"] = True
    return r, before, len(events)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="config overrides for scoring, e.g. local data paths")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    src, dst = Path(args.src), Path(args.dst)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty; choose a new --dst")
    if not args.no_eval and not java_available():
        raise SystemExit(JAVA_HELP)
    dst.mkdir(parents=True, exist_ok=True)
    for f in ["config.resolved.yaml", *(p.name for p in src.glob("manifest*.json"))]:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    recs = read_predictions(src)
    changed = tot_before = tot_after = 0
    with open(dst / "predictions.jsonl", "w") as out:
        for r in recs.values():
            new, b, a = reparse_record(r)
            changed += a != b
            tot_before += b
            tot_after += a
            out.write(json.dumps(new) + "\n")
    print(f"[reparse] {len(recs)} videos, {changed} changed; events {tot_before} -> {tot_after}")
    if not args.no_eval:
        cfg = load_config(dst / "config.resolved.yaml", args.overrides)
        evaluate_run(dst, cfg)
    return dst


if __name__ == "__main__":
    main()
