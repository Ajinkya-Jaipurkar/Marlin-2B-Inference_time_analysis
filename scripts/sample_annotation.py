"""Draw a random, fixed-seed sample of rows for the human failure labels, and
summarize the labels once filled in.

Labelling every row of annotate.csv is ~35 rows per video. A random sample of
rows gives the rates the paper needs (e.g. the share of unreferenced events
that are hallucinated) with a stated margin: +/- ~10 points at n=100.

  # 1. sample (writes <run>/annotate_sample.csv)
  uv run python scripts/sample_annotation.py --run-dir $(cat marlin_dir.txt)
  # 2. fill human_label in a spreadsheet, save as CSV (same name)
  # 3. summarize
  uv run python scripts/sample_annotation.py --run-dir $(cat marlin_dir.txt) --summarize
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

LABELS = {
    "unmatched_pred": ["correct_unreferenced", "partially_correct", "hallucinated"],
    "missed": ["truly_missed", "merged_into_other", "in_scene_text_only"],
}
COLS = ["row", "video_id", "category", "start", "end", "text", "repeat_of_earlier",
        "youtube", "human_label", "note"]


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def load_rows(run_dir: Path, system: str) -> list[dict]:
    rows = []
    for line in open(run_dir / "failures.jsonl"):
        f = json.loads(line)
        if not f.get("needs_human") or f.get("system") != system or f.get("ref_set", 1) != 1:
            continue
        if f["category"] not in LABELS:
            continue
        side = "pred" if f["category"] == "unmatched_pred" else "ref"
        (s, e), = f[f"{side}_span"]
        rows.append({"video_id": f["video_id"], "category": f["category"],
                     "idx": f[f"{side}_idx"][0], "start": round(s, 1), "end": round(e, 1),
                     "text": f[f"{side}_text"][0]})
    seen: dict = {}
    for r in sorted(rows, key=lambda r: (r["video_id"], r["category"], r["idx"])):
        k = (r["video_id"], r["category"], _norm(r["text"]))
        r["repeat_of_earlier"] = "yes" if k in seen else ""
        seen.setdefault(k, r["idx"])
    return rows


def sample(rows: list[dict], n_pred: int, n_missed: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for cat, n in (("unmatched_pred", n_pred), ("missed", n_missed)):
        pool = [r for r in rows if r["category"] == cat]
        out += rng.sample(pool, min(n, len(pool)))
    out.sort(key=lambda r: (r["video_id"], r["start"], r["category"]))
    for i, r in enumerate(out, 1):
        r["row"] = i
        r["youtube"] = f"https://youtu.be/{r['video_id']}?t={int(r['start'])}"
        r["human_label"] = r["note"] = ""
    return out


def summarize(path: Path) -> int:
    rows = list(csv.DictReader(open(path)))
    bad = [r["row"] for r in rows if r["human_label"].strip()
           and r["human_label"].strip() not in LABELS[r["category"]]]
    if bad:
        print(f"unknown labels in rows {bad}; allowed: {LABELS}")
    for cat, allowed in LABELS.items():
        got = [r["human_label"].strip() for r in rows if r["category"] == cat]
        done = [x for x in got if x in allowed]
        print(f"\n{cat}: {len(done)}/{len(got)} labelled")
        c = Counter(done)
        for lab in allowed:
            k, n = c[lab], len(done)
            if n:
                p = k / n
                half = 1.96 * (p * (1 - p) / n) ** 0.5
                print(f"  {lab:22s} {k:4d}  {100 * p:5.1f}%  (+/- {100 * half:.1f})")
        if cat == "unmatched_pred":
            rep = [r for r in rows if r["category"] == cat and r["repeat_of_earlier"] == "yes"]
            print(f"  (rows repeating an earlier caption: {len(rep)}/{len(got)})")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--system", default=None,
                    help="system to sample (default: the run's only system, else 'raw')")
    ap.add_argument("--n-pred", type=int, default=100)
    ap.add_argument("--n-missed", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    out = a.out or a.run_dir / "annotate_sample.csv"
    if a.summarize:
        return summarize(out)
    if out.exists():
        print(f"{out} exists; not overwriting your labels (use --out for a new file)")
        return 1
    if a.system is None:
        found = {json.loads(l).get("system") for l in open(a.run_dir / "failures.jsonl")}
        a.system = found.pop() if len(found) == 1 else "raw"
        print(f"system: {a.system} (found {sorted(found | {a.system})})")
    rows = load_rows(a.run_dir, a.system)
    if not rows:
        print(f"no rows to label for system {a.system!r}; pass --system")
        return 1
    picked = sample(rows, a.n_pred, a.n_missed, a.seed)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    pool = Counter(r["category"] for r in rows)
    got = Counter(r["category"] for r in picked)
    print(f"pool: {dict(pool)}  sampled: {dict(got)}  videos: {len({r['video_id'] for r in picked})}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
