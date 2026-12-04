# Figure and table plan (empirical-study framing, 2026-12-04)

The paper is an empirical study, not a method paper. Every figure and table
backs one finding and comes from one run. Numbers marked † are provisional
(n=20, YouCook2 val) and must be replaced by full-run values.

| # | Type | Finding | Content | Run | Status |
|---|---|---|---|---|---|
| Fig. 1 | Teaser timeline | All three | One long video: reference, raw Marlin (fragmented and looping), +loop cut, +self-grounding (shrunk spans) | B0, I1, I3 on 1 video | after full runs |
| Tab. 1 | Data | Scope | YouCook2 val and VidChapters-7M test: N requested and available, durations, refs/video, contamination status | `manifest.json` | partly available |
| Tab. 2 | Main DVC numbers | F1 | SODA_c, CIDEr, METEOR, P, R, F1 with CIs, per dataset | B0 full runs | pending |
| Fig. 2 | Line plot | F1 | SODA_c, P@0.3, R@0.3 vs duration bucket; secondary axis = per-frame pixels P(T) | `per_video.*.jsonl` | pending |
| Fig. 3 | Stacked bars | F1 | Failure rates per bucket: loop, fragment/split, merge, mislocalised, unmatched | `failures.jsonl` | pending |
| Tab. 3 | Interventions | F2 | B0, +loop cut, +merge, both, rep. penalty, n-gram block, nucleus, top-k oracle; paired ΔSODA_c with CI. † loop cut +0.18 [+0.02, +0.38]; merge found 0 duplicates | `run_method.py` | † pilot, pending full |
| Tab. 4 | Self-grounding | F3 | best-tIoU: caption vs global find vs local find, per bucket, paired CI; verify-stage F1. † local find −0.047 [−0.070, −0.024]; verify F1 −4.8 | `pilot_boundary.py` | † pilot, pending full |
| Fig. 4 | Diagnosis | F3 | (a) span length caption vs find († shrink ~50%); (b) histogram of caption/find tIoU († 38% agree at 0.5) | pilot outputs | † pilot |
| Tab. 5 | Cost | All | s/video and peak VRAM per intervention; tokens saved by early loop stop | `predictions.jsonl` profiles | pending |
| Tab. 6 | Analysis | F2, F3 | Merge threshold sweep, loop detector variants, window padding, budget B vs B/2 | ablation runs | later |
| Fig. 5 | Qualitative | All | 2–3 timelines, including one where the loop cut removes a correct event | — | later |

## Minimum viable paper

Tab. 1–4, Fig. 2–4. Cost (Tab. 5) is cheap to add. The qualitative figure is optional.

## Rules

* Numbers enter only through `numbers.tex`. Provisional ones use the `\prov` dagger.
* Report N, CIs and the run directory for every number.
* The held-out claim rests on VidChapters-7M. YouCook2 is flagged as possibly seen in training.
