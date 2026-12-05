"""Characterize why the verify stage hurts (offline: CPU + Java, no GPU).

Reads a run_method run dir whose combos include verify and uses only what was
logged (coarse span, find() span, window, agreement, reason, seconds). Nothing
is re-generated. For each verify combo it reports:

  answers       reason counts: accepted / unparsed / degenerate / disagrees
  shrink        refined_len / coarse_len (quantiles); share of answers < 0.5x
  window bias   find() span touching the window start or end (within 0.5 s),
                and refined_len / window_len
  agreement     tIoU(find, coarse): quantiles, share == 0, share < 0.1/0.3/0.5
  vs reference  per event, best tIoU with any reference event for the coarse
                span vs the find() span: is find() closer to the reference
                than the caption pass was? (wins/losses, mean change)
  lengths       mean reference event length vs coarse vs find() lengths
  replay        min_agreement in {0 (=valid), 0.1, 0.3, 0.5, 1.01 (=never)}
                re-applied to the logged answers and rescored (SODA_c, P, R, F1)
  by duration   the shrink / agreement / reference-tIoU summaries per bucket

Verify is treated as a negative result to characterize, not a stage to tune.
The replay only re-thresholds answers that were already generated, so it is
exact for the agreement rule (same answers, different acceptance threshold).

  uv run python scripts/diagnose_verify.py --run-dir runs/local/method-XYZ
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import JAVA_HELP, java_available, read_predictions  # noqa: E402
from mdvc.config import load_config  # noqa: E402
from mdvc.types import Event  # noqa: E402

REPLAY = (0.0, 0.1, 0.3, 0.5, 1.01)
EDGE = 0.5  # seconds


def _q(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    xs = np.asarray([x for x in xs if x is not None], dtype=float)
    if not len(xs):
        return {"n": 0}
    return {"n": int(len(xs)), "mean": float(xs.mean()), **{f"q{int(q * 100)}": float(np.quantile(xs, q)) for q in qs}}


def best_ref_tiou(span, refs: list[Event]) -> float:
    from mdvc.metrics.api import tiou

    return max((tiou(tuple(span), (r.start, r.end)) for r in refs), default=0.0)


# Settings added after a run was made: the value that reproduces that run
# (the rule did not exist, so it never fired).
LEGACY_OFF = {"loops": {"text_max_repeats": 0, "block_len": 0}}
TOL = 1e-3


def run_settings(run: Path, cfg: dict) -> tuple[dict, list[str]]:
    """The method settings the run itself used: manifest.method_settings (written by
    run_method), else the run's config.resolved.yaml. Never the current defaults."""
    import dataclasses

    from mdvc.method.loops import LoopSettings
    from mdvc.method.merge import MergeSettings
    from mdvc.method.verify import VerifySettings

    notes = []
    saved = None
    for mp in sorted(run.glob("manifest*.json")):
        saved = json.loads(mp.read_text()).get("method_settings")
        if saved:
            notes.append(f"settings from {mp.name}")
            break
    if not saved:
        saved = cfg.get("method") or {}
        notes.append("settings from config.resolved.yaml")
    out = {}
    for name, cls in (("loops", LoopSettings), ("merge", MergeSettings), ("verify", VerifySettings)):
        d = dict(saved.get(name) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        for k in sorted(set(d) - known):
            notes.append(f"{name}.{k} ignored (unknown to this version)")
            d.pop(k)
        for k, v in LEGACY_OFF.get(name, {}).items():
            if k not in d:
                d[k] = v
                notes.append(f"{name}.{k} missing in run, set to {v} (rule did not exist)")
        out[name] = cls(**d)
    return out, notes


def _aligned(inputs: list[Event], decisions: list[dict]) -> bool:
    for d in decisions:
        if d["index"] >= len(inputs):
            return False
        c = d.get("coarse")
        if c and (abs(inputs[d["index"]].start - c[0]) > TOL or abs(inputs[d["index"]].end - c[1]) > TOL):
            return False
    return len(inputs) == len(decisions)


def verify_inputs(rec: dict, combo: str, stages: list[str], settings: dict, duration) -> tuple[list[Event] | None, str]:
    """Re-create the events that went into verify. Returns (events, source).

    1. re-run the deterministic stages before verify with the run's settings and
       check every logged coarse span lines up;
    2. else, when verify is the last stage, read them back from the logged
       decisions (coarse span) and the combo's output (caption text, in order);
    3. else give up on this video (None)."""
    from mdvc.method.pipeline import apply_stages

    decisions = next(lg for lg in rec["method_log"][combo] if lg["stage"] == "verify")["decisions"]
    raw = [Event(*x) for x in rec["systems"]["raw"]]
    pre = stages[:stages.index("verify")]
    ev = apply_stages(raw, pre, settings, duration=duration)[0]
    if _aligned(ev, decisions):
        return ev, "replayed"
    if stages[-1] != "verify":
        return None, "misaligned"
    outs = iter(Event(*x) for x in rec["systems"].get(combo, []))
    rebuilt = []
    for d in decisions:
        if d["decision"] == "dropped":
            if not d.get("coarse"):
                return None, "misaligned"
            rebuilt.append(Event(d["coarse"][0], d["coarse"][1], ""))  # text not logged
            continue
        o = next(outs, None)
        if o is None:
            return None, "misaligned"
        if d.get("coarse"):
            o = Event(d["coarse"][0], d["coarse"][1], o.text)
        rebuilt.append(o)
    return rebuilt, "from_log"


def replay(inputs: list[Event], decisions: list[dict], thr: float, min_len: float) -> list[Event]:
    out = []
    for d in decisions:
        ev = inputs[d["index"]]
        span = d.get("refined")
        if d["decision"] == "skipped_max_events" or span is None or span[1] - span[0] < min_len:
            out.append(ev)
            continue
        agree = d.get("agreement")
        if agree is None:
            from mdvc.metrics.api import tiou

            agree = tiou(tuple(span), (ev.start, ev.end))
        out.append(Event(span[0], span[1], ev.text) if agree >= thr else ev)
    return out


def event_rows(samples, recs, combo, stages, settings) -> list[dict]:
    rows = []
    for s in samples:
        r = recs[s.video_id]
        vlog = next((lg for lg in (r.get("method_log") or {}).get(combo, []) if lg.get("stage") == "verify"), None)
        if vlog is None:
            continue
        refs = [e for ref in s.references for e in ref]
        for d in vlog["decisions"]:
            if d["decision"] == "skipped_max_events":
                rows.append({"video_id": s.video_id, "duration": s.duration, "reason": "skipped_max_events"})
                continue
            cs, ce = d["coarse"]
            ws, we = d["window"]
            span = d.get("refined")
            row = {"video_id": s.video_id, "duration": s.duration, "reason": d["reason"],
                   "decision": d["decision"], "seconds": d.get("seconds", 0.0), "cached": d.get("cached"),
                   "coarse_len": ce - cs, "window_len": we - ws,
                   "coarse_ref_tiou": best_ref_tiou((cs, ce), refs)}
            if span is not None:
                fl = span[1] - span[0]
                row.update(find_len=fl, shrink=fl / (ce - cs) if ce > cs else None,
                           find_over_window=fl / (we - ws) if we > ws else None,
                           at_window_start=abs(span[0] - ws) <= EDGE, at_window_end=abs(span[1] - we) <= EDGE,
                           agreement=d.get("agreement"), find_ref_tiou=best_ref_tiou(span, refs))
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    reasons: dict = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    ans = [r for r in rows if "find_len" in r]
    agree = [r["agreement"] for r in ans if r.get("agreement") is not None]
    paired = [(r["coarse_ref_tiou"], r["find_ref_tiou"]) for r in ans]
    out = {
        "n_events": n, "reasons": reasons,
        "answered_rate": len(ans) / n if n else float("nan"),
        "shrink": _q(r["shrink"] for r in ans),
        "shrink_below_0.5": float(np.mean([r["shrink"] < 0.5 for r in ans if r.get("shrink") is not None]))
        if ans else float("nan"),
        "find_over_window": _q(r["find_over_window"] for r in ans),
        "at_window_start": float(np.mean([r["at_window_start"] for r in ans])) if ans else float("nan"),
        "at_window_end": float(np.mean([r["at_window_end"] for r in ans])) if ans else float("nan"),
        "agreement": _q(agree),
        "agreement_zero": float(np.mean([a == 0 for a in agree])) if agree else float("nan"),
        **{f"agreement_below_{t}": float(np.mean([a < t for a in agree])) if agree else float("nan")
           for t in (0.1, 0.3, 0.5)},
        "lengths": {"coarse": _q(r["coarse_len"] for r in rows if "coarse_len" in r),
                    "find": _q(r["find_len"] for r in ans)},
    }
    if paired:
        c, f = np.array(paired).T
        out["vs_reference"] = {"coarse_best_tiou": float(c.mean()), "find_best_tiou": float(f.mean()),
                               "find_better": int((f > c).sum()), "find_worse": int((f < c).sum()),
                               "equal": int((f == c).sum()),
                               "coarse_hit@0.5": float((c >= 0.5).mean()), "find_hit@0.5": float((f >= 0.5).mean())}
    secs = [r["seconds"] for r in rows if "seconds" in r]
    out["seconds_per_event"] = float(np.mean(secs)) if secs else float("nan")
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--out", default=None, help="JSON report (default <run-dir>/verify_diagnostics.json)")
    ap.add_argument("--no-replay", action="store_true", help="skip rescoring (no Java needed)")
    args = ap.parse_args(argv)
    if not args.no_replay and not java_available():
        raise SystemExit(JAVA_HELP)
    run = Path(args.run_dir)
    cfg = load_config(run / "config.resolved.yaml", args.overrides)
    mans = sorted(run.glob("manifest*.json"))
    if not mans:
        raise SystemExit(f"{run}: no manifest*.json; is this a run_method run dir?")
    man = json.loads(mans[0].read_text())
    combos = {k: v for k, v in man["combos"].items() if "verify" in v}
    if not combos:
        raise SystemExit(f"{run}: no combo with verify in {man['combos']}")

    from mdvc.data import load_samples
    from mdvc.method.pipeline import apply_stages
    from mdvc.metrics.api import aggregate_by_duration, evaluate_videos

    settings, notes = run_settings(run, cfg)
    for n in notes:
        print(f"[settings] {n}")
    recs = read_predictions(run)
    samples = [s for s in load_samples(cfg) if s.video_id in recs and not recs[s.video_id].get("error")]
    edges = cfg["eval"]["duration_buckets"]
    report: dict = {"run": str(run), "n_videos": len(samples), "settings_notes": notes,
                    "verify_settings": settings["verify"].__dict__, "combos": {}}
    for combo, stages in combos.items():
        rows = event_rows(samples, recs, combo, stages, settings)
        rep = {"stages": stages, "overall": summarize(rows), "by_duration": {}}
        for lo, hi in zip(edges[:-1], edges[1:]):
            sub = [r for r in rows if r["duration"] is not None and lo <= r["duration"] < hi]
            if sub:
                rep["by_duration"][f"[{lo:g},{hi:g})s"] = summarize(sub)
        if not args.no_replay:
            rep["replay"] = {}
            inputs, sources = {}, {}
            for s in samples:
                if not any(lg.get("stage") == "verify" for lg in recs[s.video_id].get("method_log", {}).get(combo, [])):
                    sources[s.video_id] = "no_verify_log"
                    continue
                ev, src = verify_inputs(recs[s.video_id], combo, stages, settings, s.duration)
                sources[s.video_id] = src
                if ev is not None:
                    inputs[s.video_id] = ev
            rep["input_recovery"] = {k: sum(v == k for v in sources.values()) for k in sorted(set(sources.values()))}
            skipped = sorted(v for v, src in sources.items() if v not in inputs)
            if skipped:
                rep["replay_skipped_videos"] = skipped
                print(f"[replay] {combo}: {len(skipped)} video(s) could not be aligned and are left out: {skipped}")
            rsamples = [s for s in samples if s.video_id in inputs]
            if not rsamples:
                report["combos"][combo] = rep
                continue
            post = stages[stages.index("verify") + 1:]
            vs = settings["verify"]
            # sanity: replaying at the run's own threshold must give the logged output
            if vs.rule == "agreement" and not vs.drop_ungrounded and not vs.drop_on_reject:
                same = 0
                for s in rsamples:
                    vlog = next(lg for lg in recs[s.video_id]["method_log"][combo] if lg["stage"] == "verify")
                    got = replay(inputs[s.video_id], vlog["decisions"], vs.min_agreement, vs.min_len)
                    if post:
                        got = apply_stages(got, post, settings, duration=s.duration)[0]
                    want = [Event(*x) for x in recs[s.video_id]["systems"].get(combo, [])]
                    same += len(got) == len(want) and all(
                        abs(a.start - b.start) <= TOL and abs(a.end - b.end) <= TOL for a, b in zip(got, want))
                rep["replay_reproduces_logged"] = f"{same}/{len(rsamples)}"
                print(f"[replay] {combo}: replay at min_agreement {vs.min_agreement} reproduces the logged "
                      f"output on {same}/{len(rsamples)} videos")
            for thr in REPLAY:
                preds = {}
                for s in rsamples:
                    vlog = next(lg for lg in recs[s.video_id]["method_log"][combo] if lg["stage"] == "verify")
                    preds[s.video_id] = replay(inputs[s.video_id], vlog["decisions"], thr, vs.min_len)
                    if post:  # anything after verify in the combo is re-applied too
                        preds[s.video_id] = apply_stages(preds[s.video_id], post, settings,
                                                         duration=s.duration)[0]
                pv = evaluate_videos(preds, rsamples, cfg["eval"]["tiou_thresholds"], True,
                                     seed=cfg["run"].get("seed", 0))
                n = len(pv)
                p = sum(x["Precision_Mean"] for x in pv) / n
                r_ = sum(x["Recall_Mean"] for x in pv) / n
                rep["replay"][str(thr)] = {
                    "SODA_c": sum(x["SODA_c"] for x in pv) / n, "P": p, "R": r_,
                    "F1": 2 * p * r_ / (p + r_) if p + r_ else 0.0,
                    "by_duration": {k: v.get("SODA_c", {}).get("mean")
                                    for k, v in aggregate_by_duration(pv, edges, bootstrap=0).items()}}
        report["combos"][combo] = rep
        o = rep["overall"]
        print(f"\n== {combo} ({o['n_events']} events, {len(samples)} videos)")
        print(f"reasons {o['reasons']}  answered {100 * o['answered_rate']:.0f}%")
        sh, ag = o["shrink"], o["agreement"]
        if sh.get("n"):
            print(f"shrink find/coarse: median {sh['q50']:.2f} [q10 {sh['q10']:.2f}, q90 {sh['q90']:.2f}]"
                  f"  <0.5x: {100 * o['shrink_below_0.5']:.0f}%")
            print(f"find span at window start {100 * o['at_window_start']:.0f}%, end {100 * o['at_window_end']:.0f}%,"
                  f" find/window median {o['find_over_window']['q50']:.2f}")
        if ag.get("n"):
            print(f"agreement tIoU(find, coarse): median {ag['q50']:.2f}; ==0 {100 * o['agreement_zero']:.0f}%,"
                  f" <0.1 {100 * o['agreement_below_0.1']:.0f}%, <0.3 {100 * o['agreement_below_0.3']:.0f}%,"
                  f" <0.5 {100 * o['agreement_below_0.5']:.0f}%")
        vr = o.get("vs_reference")
        if vr:
            print(f"best tIoU with a reference event: coarse {vr['coarse_best_tiou']:.3f} vs find "
                  f"{vr['find_best_tiou']:.3f} (find better {vr['find_better']}, worse {vr['find_worse']});"
                  f" hit@0.5 coarse {100 * vr['coarse_hit@0.5']:.0f}% vs find {100 * vr['find_hit@0.5']:.0f}%")
        print(f"seconds/event {o['seconds_per_event']:.1f}")
        for thr, v in (rep.get("replay") or {}).items():
            label = {"0.0": "valid only", "1.01": "never (coarse)"}.get(thr, f"min_agreement {thr}")
            print(f"  replay {label:<22} SODA_c {100 * v['SODA_c']:6.2f}  P {100 * v['P']:5.1f}"
                  f"  R {100 * v['R']:5.1f}  F1 {100 * v['F1']:5.1f}")
    out = Path(args.out) if args.out else run / "verify_diagnostics.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nreport: {out}")
    return report


if __name__ == "__main__":
    main()
