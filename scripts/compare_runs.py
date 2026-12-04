"""One table across scored runs: decoding-time fixes vs post-hoc cutting.

Each --sys is LABEL=RUN_DIR[:SYSTEM] (SYSTEM defaults to the run's only system,
or "raw"). Runs must already be scored (per_video.<SYSTEM>.jsonl present;
`mdvc-eval` or run_method does that). Rows are restricted to the videos every
system has, so the comparison is paired. The first --sys is the reference for
paired deltas (95% bootstrap CI over videos).

Columns: SODA_c, CIDEr, METEOR, P, R, F1 (of means), mean predicted events,
mean output tokens, share of captions that hit max_new_tokens, mean caption
seconds/video, plus post-hoc seconds/video (find() time for verify combos).

  uv run python scripts/compare_runs.py \
      --sys greedy=runs/local/baseline-A \
      --sys rep1.1=runs/local/baseline-rep11 \
      --sys ngram4=runs/local/baseline-ng4 \
      --sys loopstop=runs/local/baseline-loopstop \
      --sys posthoc=runs/local/method-B:loops
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import read_predictions  # noqa: E402
from mdvc.runio import read_jsonl  # noqa: E402

METRICS = [("SODA_c", "SODA_c"), ("CIDER", "CIDEr"), ("METEOR", "METEOR"),
           ("Precision_Mean", "P"), ("Recall_Mean", "R")]


def parse_spec(spec: str) -> tuple[str, Path, str | None]:
    label, _, rest = spec.partition("=")
    if not rest:
        raise SystemExit(f"--sys {spec!r}: expected LABEL=RUN_DIR[:SYSTEM]")
    path, _, system = rest.partition(":")
    return label, Path(path), system or None


def pick_system(run: Path, system: str | None) -> str:
    have = sorted(p.name[len("per_video."):-len(".jsonl")] for p in run.glob("per_video.*.jsonl"))
    if not have:
        raise SystemExit(f"{run}: not scored yet (no per_video.*.jsonl); run mdvc-eval first")
    if system:
        if system not in have:
            raise SystemExit(f"{run}: no system {system!r}; have {have}")
        return system
    if len(have) == 1:
        return have[0]
    if "raw" in have:
        return "raw"
    raise SystemExit(f"{run}: several systems {have}; pass RUN_DIR:SYSTEM")


def load(label: str, run: Path, system: str | None) -> dict:
    system = pick_system(run, system)
    rows = {r["key"]: r for r in read_jsonl(run / f"per_video.{system}.jsonl")}
    recs = read_predictions(run)
    extra = {}
    for vid, r in recs.items():
        cap = r.get("caption") or {}
        prof = cap.get("profile") or {}
        cost = (r.get("cost_s") or {}).get(system) or {}
        extra[vid] = {"n_events": len((r.get("systems") or {}).get(system, [])),
                      "tokens": cap.get("n_output_tokens"),
                      "hit_limit": cap.get("hit_token_limit"),
                      "caption_s": prof.get("wall_s"),
                      "posthoc_s": cost.get("standalone", 0.0) if cost else 0.0}
    gen = None
    cp = run / "config.resolved.yaml"
    if cp.exists():
        import yaml

        m = (yaml.safe_load(cp.read_text()) or {}).get("model") or {}
        gen = {"generation_kwargs": m.get("generation_kwargs"), "loop_stop": m.get("loop_stop")}
    return {"label": label, "run": str(run), "system": system, "rows": rows, "extra": extra, "decoding": gen}


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(systems: list[dict], bootstrap: int = 2000) -> dict:
    ids = sorted(set.intersection(*(set(s["rows"]) for s in systems)))
    if not ids:
        raise SystemExit("no video is scored in every run")
    ref = systems[0]
    table = []
    for s in systems:
        row = {"label": s["label"], "run": s["run"], "system": s["system"], "decoding": s["decoding"]}
        for k, name in METRICS:
            row[name] = _mean(s["rows"][v].get(k, 0.0) for v in ids)
        p, r = row["P"], row["R"]
        row["F1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        ex = [s["extra"].get(v, {}) for v in ids]
        row["events"] = _mean(e.get("n_events") for e in ex)
        row["out_tokens"] = _mean(e.get("tokens") for e in ex)
        hits = [e.get("hit_limit") for e in ex if e.get("hit_limit") is not None]
        row["hit_limit_rate"] = float(np.mean(hits)) if hits else float("nan")
        row["caption_s"] = _mean(e.get("caption_s") for e in ex)
        row["posthoc_s"] = _mean(e.get("posthoc_s") for e in ex)
        if s is not ref:
            row["delta_vs_ref"] = {}
            for k, name in (("SODA_c", "SODA_c"), ("CIDER", "CIDEr"), ("METEOR", "METEOR")):
                a = np.array([float(s["rows"][v].get(k, 0.0)) for v in ids])
                b = np.array([float(ref["rows"][v].get(k, 0.0)) for v in ids])
                m, lo, hi = paired_ci(a, b, bootstrap)
                row["delta_vs_ref"][name] = {"mean": m, "ci95": [lo, hi],
                                             "wins": int((a > b).sum()), "losses": int((a < b).sum())}
        table.append(row)
    return {"n_videos": len(ids), "video_ids": ids, "reference": ref["label"], "table": table}


def print_table(rep: dict) -> None:
    print(f"\n{rep['n_videos']} videos common to all runs; deltas vs {rep['reference']!r} (x100, 95% CI)")
    hdr = f"{'system':<16}{'SODA_c':>8}{'CIDEr':>8}{'METEOR':>8}{'P':>7}{'R':>7}{'F1':>7}" \
          f"{'#ev':>6}{'tok':>7}{'@lim':>6}{'cap s':>7}{'post s':>7}   dSODA_c [CI] (W/L)"
    print(hdr)
    for r in rep["table"]:
        d = (r.get("delta_vs_ref") or {}).get("SODA_c")
        ds = (f"{100 * d['mean']:+.2f} [{100 * d['ci95'][0]:+.2f},{100 * d['ci95'][1]:+.2f}] "
              f"({d['wins']}/{d['losses']})") if d else "ref"
        print(f"{r['label']:<16}{100 * r['SODA_c']:8.2f}{100 * r['CIDEr']:8.2f}{100 * r['METEOR']:8.2f}"
              f"{100 * r['P']:7.1f}{100 * r['R']:7.1f}{100 * r['F1']:7.1f}{r['events']:6.1f}"
              f"{r['out_tokens']:7.0f}{100 * r['hit_limit_rate']:5.0f}%{r['caption_s']:7.1f}"
              f"{r['posthoc_s']:7.1f}   {ds}")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", dest="systems", action="append", required=True,
                    help="LABEL=RUN_DIR[:SYSTEM]; first one is the reference")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args(argv)
    rep = compare([load(*parse_spec(s)) for s in args.systems], args.bootstrap)
    print_table(rep)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2, default=float))
        print(f"report: {args.out}")
    return rep


if __name__ == "__main__":
    main()
