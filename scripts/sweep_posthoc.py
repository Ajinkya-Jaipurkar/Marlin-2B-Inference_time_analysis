"""Sweep post-hoc stage thresholds on a DEV baseline run (CPU + Java, no GPU).

  --stage loops   grid over the content-only loop rules (text_repeat,
                  block_repeat) and their similarity threshold.
  --stage merge   grid over tau (tIoU 0.1..0.5) x sigma (caption similarity)
                  x similarity kind; by default applied after the configured
                  loop stage (the order the pipeline uses), --no-pre for raw.
                  Also reports how many near-duplicate candidate pairs exist at
                  all (overlap tIoU >= t, best caption similarity), so "merge
                  never fires" can be told apart from a threshold artefact.

Each setting is scored with the standard evaluator on the baseline's videos.
Selection: highest mean SODA_c; ties (within 1e-4) go to the setting that keeps
more events (cuts less). Every video used here is a DEV video from then on:
report test numbers only on videos not used for tuning.

  uv run python scripts/sweep_posthoc.py --stage loops --config configs/local.yaml \
      --baseline runs/local/baseline-20261204-163255
  uv run python scripts/sweep_posthoc.py --stage merge --config configs/local.yaml \
      --baseline runs/local/baseline-20261204-163255 --set method.loops.text_max_repeats=2
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import JAVA_HELP, java_available, read_predictions  # noqa: E402
from mdvc.config import load_config  # noqa: E402
from mdvc.types import Event  # noqa: E402

GRIDS = {
    "loops": {"text_max_repeats": [0, 1, 2, 3], "block_len": [0, 2, 3], "text_sim": [0.8, 0.9, 1.0]},
    "merge": {"tau": [0.1, 0.2, 0.3, 0.4, 0.5], "sigma": [0.2, 0.3, 0.5, 0.7], "similarity": ["jaccard"]},
}
PAIR_TIOU = (0.1, 0.3, 0.5)


def raw_events(rec: dict) -> list[Event]:
    """Events in emission order (the caption's own list), else the first system."""
    cap = (rec.get("caption") or {}).get("events") or []
    if cap:
        return [Event(e["start"], e["end"], e["text"]) for e in cap]
    systems = rec.get("systems") or {}
    return [Event(*x) for x in next(iter(systems.values()), [])]


def settings_grid(stage: str, base, grid: dict) -> list:
    keys = list(grid)
    out = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        d = dict(zip(keys, combo))
        if stage == "loops" and d.get("text_max_repeats") == 0 and d.get("block_len") == 0 \
                and d.get("text_sim") != grid["text_sim"][0]:
            continue  # text_sim is irrelevant when both content rules are off
        out.append((d, dataclasses.replace(base, **d)))
    return out


def candidate_pairs(events: dict[str, list[Event]], kind: str = "jaccard") -> dict:
    """Overlapping event pairs per tIoU floor, with the caption similarity of each:
    the upper bound on what any merge threshold could act on."""
    from mdvc.method.text import similarity
    from mdvc.metrics.api import tiou

    out = {}
    for t in PAIR_TIOU:
        sims = []
        for ev in events.values():
            for i in range(len(ev)):
                for j in range(i + 1, len(ev)):
                    if tiou((ev[i].start, ev[i].end), (ev[j].start, ev[j].end)) >= t:
                        sims.append(similarity(ev[i].text, ev[j].text, kind))
        sims.sort()
        out[f"tiou>={t}"] = {
            "pairs": len(sims),
            "videos_with_pair": sum(any(tiou((a.start, a.end), (b.start, b.end)) >= t
                                        for k, a in enumerate(ev) for b in ev[k + 1:])
                                    for ev in events.values()),
            "sim_quantiles": {q: sims[min(int(q * len(sims)), len(sims) - 1)] for q in (0.5, 0.9, 1.0)}
            if sims else {},
            "sim>=0.3": sum(s >= 0.3 for s in sims), "sim>=0.5": sum(s >= 0.5 for s in sims)}
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=sorted(GRIDS), required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--no-pre", action="store_true", help="merge: sweep on raw events, not after loops")
    ap.add_argument("--embedding", action="store_true",
                    help="merge: also sweep similarity=embedding (needs sentence-transformers)")
    ap.add_argument("--out", default=None, help="JSON report (default <baseline>/sweep_<stage>.json)")
    args = ap.parse_args(argv)
    if not java_available():
        raise SystemExit(JAVA_HELP)
    cfg = load_config(args.config, args.overrides)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_method import inherit_data_from_baseline

    base = Path(args.baseline)
    inherit_data_from_baseline(cfg, base, args.overrides)

    from mdvc.data import load_samples
    from mdvc.method.loops import detect_and_truncate
    from mdvc.method.merge import merge_events
    from mdvc.method.pipeline import settings_from_cfg
    from mdvc.metrics.api import evaluate_videos

    recs = read_predictions(base)
    samples = [s for s in load_samples(cfg) if s.video_id in recs and not recs[s.video_id].get("error")]
    if not samples:
        raise SystemExit(f"{base}: no successful predictions for the configured dataset")
    durs = {s.video_id: s.duration for s in samples}
    raws = {s.video_id: raw_events(recs[s.video_id]) for s in samples}
    st_all = settings_from_cfg(cfg)
    th = cfg["eval"]["tiou_thresholds"]

    def score(preds: dict) -> dict:
        rows = evaluate_videos(preds, samples, th, True, seed=cfg["run"].get("seed", 0))
        n = len(rows)
        p = sum(r["Precision_Mean"] for r in rows) / n
        r_ = sum(r["Recall_Mean"] for r in rows) / n
        return {"SODA_c": sum(r["SODA_c"] for r in rows) / n, "CIDEr": sum(r["CIDER"] for r in rows) / n,
                "P": p, "R": r_, "F1": 2 * p * r_ / (p + r_) if p + r_ else 0.0,
                "n_events": sum(map(len, preds.values()))}

    inputs = raws
    pre = None
    if args.stage == "merge" and not args.no_pre:
        inputs = {v: detect_and_truncate(ev, st_all["loops"], durs[v])[0] for v, ev in raws.items()}
        pre = {"loops": st_all["loops"].__dict__}
    report: dict = {"stage": args.stage, "baseline": str(base), "n_videos": len(samples),
                    "video_ids": [s.video_id for s in samples], "pre": pre,
                    "note": "DEV sweep: do not report test results on these videos.",
                    "raw": {"setting": "raw", **score(raws)}}
    if pre:
        report["input"] = {"setting": "after loops", **score(inputs)}
    if args.stage == "merge":
        report["candidate_pairs"] = candidate_pairs(inputs)
    grid = dict(GRIDS[args.stage])
    if args.stage == "merge" and args.embedding:
        grid["similarity"] = ["jaccard", "embedding"]

    results = []
    for d, st in settings_grid(args.stage, st_all[args.stage], grid):
        preds, fired = {}, {}
        for vid, ev in inputs.items():
            if args.stage == "loops":
                out, log = detect_and_truncate(ev, st, durs[vid])
                events = [f["rule"] for f in log["fired"]]
            else:
                out, log = merge_events(ev, st)
                events = [m["rule"] for m in log["merges"]]
            preds[vid] = out
            for rule in events:
                fired[rule] = fired.get(rule, 0) + 1
        res = {"setting": d, **score(preds), "fired": fired,
               "videos_changed": sum(len(preds[v]) != len(inputs[v]) for v in inputs)}
        results.append(res)
        print(f"{json.dumps(d):<64} SODA_c {100 * res['SODA_c']:6.2f}  F1 {100 * res['F1']:6.2f}"
              f"  events {res['n_events']:5d}  changed {res['videos_changed']:3d}  {fired}")
    best_soda = max(r["SODA_c"] for r in results)
    best = max((r for r in results if r["SODA_c"] >= best_soda - 1e-4), key=lambda r: r["n_events"])
    report.update(best=best, all=results)
    out = Path(args.out) if args.out else (base if base.is_dir() else base.parent) / f"sweep_{args.stage}.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    ref = report.get("input", report["raw"])
    print(f"\n{ref['setting']}: SODA_c {100 * ref['SODA_c']:.2f}  F1 {100 * ref['F1']:.2f}")
    print(f"best: {best['setting']}  SODA_c {100 * best['SODA_c']:.2f}  F1 {100 * best['F1']:.2f}")
    if args.stage == "merge":
        for k, v in report["candidate_pairs"].items():
            print(f"candidate pairs {k}: {v['pairs']} in {v['videos_with_pair']} videos, "
                  f"sim>=0.3: {v['sim>=0.3']}, sim>=0.5: {v['sim>=0.5']}, quantiles {v['sim_quantiles']}")
    print("use with: " + " ".join(f"--set method.{args.stage}.{k}={v}" for k, v in best["setting"].items()))
    print(f"report: {out}")
    return report


if __name__ == "__main__":
    main()
