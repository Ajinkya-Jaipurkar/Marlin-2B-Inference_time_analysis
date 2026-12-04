# Figure and table plan

Every figure and table is tied to one claim and one run. Nothing is drawn until
the run exists. "Run" names refer to `scripts/` in this repo.

| # | Type | Claim it supports | Content | Run that produces it | Status |
|---|---|---|---|---|---|
| Fig. 1 | Teaser timeline | Raw small-model DVC output is loopy and over-segmented; cleaning fixes it | One long YouCook2/ViTT video: reference, raw Marlin, after pipeline. Colour = matched / duplicate / loop / unmatched | B0 + pipeline on 1 video | needs pipeline |
| Fig. 2 | Method diagram | Pipeline is three cheap, separable stages | Raw text → loop truncation → merge → (local-window `find`) → output; GPU cost per stage annotated | none (drawing) | can draw now; stage 3 dashed until pilot |
| Fig. 3 | Line plot | Quality falls with length at fixed budget (RQ1) | x = duration bucket (0/60/120/240/384/∞ s); y = SODA_c, P@0.3, R@0.3 with CIs; secondary axis = per-frame pixels P(T) | B0 full run, `per_video.*.jsonl` | needs full run |
| Fig. 4 | Stacked bars | Which failures grow with length | Per bucket: rate of loop / duplicate / merge / split / mislocalised / unmatched | `failures.jsonl` from B0 | needs full run |
| Fig. 5 | Qualitative | Where the method helps and where it fails | 2–3 timelines incl. one failure of the method | pipeline runs | later |
| Tab. 1 | Data | Honest scope | Dataset, split, N requested/available, mean duration, refs/video, contamination status | `manifest.json` | partly available |
| Tab. 2 | Main results (RQ2) | Pipeline improves DVC over raw and decoding baselines | Rows: B0, B1 (Qwen3.5-2B), rep. penalty, n-gram block, nucleus, +trunc, +trunc+merge, +all. Cols: SODA_c, CIDEr, METEOR, F1 per dataset, paired Δ with CI | B0, B1, pipeline | needs runs |
| Tab. 3 | Boundary pilot (RQ3) | Local-window re-grounding beats caption-mode boundaries | best-tIoU: caption vs global find vs local find, per bucket, paired CI; rejection rate | `pilot_boundary.py` → `pilot_summary.json` | running |
| Tab. 4 | Cost | Pipeline is cheap | s/video and peak VRAM per stage; tokens saved by early loop stop | `predictions.jsonl` profiles | needs runs |
| Tab. 5 | Ablations | Each design choice matters (or not) | Merge thresholds, span rule, loop detector variant, window padding, budget B vs B/2, pipeline on Qwen control, top-k oracle | ablation runs | later |

## Minimum viable paper (if time runs short)

Fig. 2, Fig. 3, Fig. 4, Tab. 1, Tab. 2 (trunc + merge only), Tab. 4. Refinement
and Tab. 3 are dropped if the pilot is negative, and the negative result goes
into Ablations as a short paragraph with the budget arithmetic explaining it.

## Rules

* All numbers flow through `numbers.tex`; tables are generated from `metrics.json` by a script (to write), not typed.
* Report N, CIs and the run directory for every number.
* Primary claims rest on the held-out set; YouCook2 is reported but flagged as possibly contaminated.
