# Held-out DVC evaluation sets for Marlin-2B (updated 2026-12-04)

Numbers below are quoted from the cited sources or marked as estimates. Nothing
about the Hugging Face copies has been run from here (this environment cannot
reach Hugging Face or YouTube). Run each fetch script's `audit` first.

## Decision

* **Primary: VidChapters-7M test**, a duration-stratified subset of up to 15 minutes. Default:
  50 videos in each of (0,2], (2,5], (5,10] and (10,15] minutes, so 200 videos.
* **ViTT: dropped for now.** The official file is AccessDenied, and the only full mirror
  (HF `WHB139426/vitt`) was deleted on 2026-12-04. Only train-split derivatives
  survive (TimeIT: 5,141 ViTT items; TRACE `dense_video_caption/ViTT/coco_fmt.json`).
  They have one reference each, YouTube-only videos, and are reformatted by third
  parties. That is usable as a later secondary set, not as the main one.
* In-distribution reference only: YouCook2 val (Marlin trained on YouCook2).

## Marlin-2B declared training data (model card)

Caption mode: ActivityNet, LSMDC, YouCook2, COIN, GOT-10k/LaSOT (dense captions
from Gemini). Also: Charades, Charades-Ego, TREC-VTT, WebVid-10M, HC-STVG,
VidSTG, TimeLens(-100K). TimeLens-100K samples CosMo-Cap, InternVid-VTime,
DiDeMo, QuerYD, **HiREST** "etc." (TimeLens paper, arXiv 2512.14698).
Qwen3.5's video data is not itemised (the Qwen3-VL report, 2511.21631, names no DVC
dataset), so no set can be called "unseen by the backbone".

## VidChapters-7M test

* **Paper (arXiv 2309.13952):** 817K videos with 6.8M chapters, split 801K / 8.2K / 8.2K. The
  whole-dataset means are 1,354 s per video, 8.3 chapters and 5.4 words per title.
* **Chapter-Llama (CVPR 2025, arXiv 2504.00072)** uses the official test set of
  about 8.1k videos: 4,891 short (<15 min), 1,736 medium (15–30) and 892 long (30–60).
  On All it reports Chapter-Llama at 45.3 F1 / 19.3 SODA / 100.9 CIDEr and Vid2Seq at
  26.7 / 11.6 / 55.8. Those models use speech (ASR) and were trained on VidChapters, so
  they are context for the paper, not baselines for a vision-only, training-free method.
* **Access:** `datasets/lucas-ventura/chapter-llama` (MIT) hosts
  `docs/subset_data/chapters/chapters_{test,s_test,m_test,l_test}.json` and raw
  videos at `videos/<id[:2]>/<id>.mp4`. The README says the
  test videos are included. The original annotations are on Google Drive from the
  VidChapters project page.
* **Overlap with Marlin's data:** VidChapters is not declared. Small residual risk: TimeLens-100K includes
  YouTube-sourced InternVid/CosMo-Cap clips. If those releases list YouTube ids,
  intersect them with our sampled ids and report the count.

### Caveats to carry into the paper

1. **The references come from speech and the uploader.** Chapter titles are written by uploaders and often
   follow speech or topic rather than the visuals. Marlin sees frames only, so expect
   low absolute scores. Claims should be relative (windowing vs single pass vs
   naive chunking, on the same videos), with localisation P/R/F1 as the
   primary metric and SODA_c, CIDEr and METEOR as secondary.
2. **Granularity mismatch.** Chapters are coarse (a few per video), while Marlin emits many
   fine events. Report the predicted-vs-reference event count ratio, and consider an
   event-merging step or a chapter-level prompt as a controlled variant.
3. **Metadata leakage.** Never feed the title or description: uploaders paste the
   chapter list into descriptions. The loader keeps them only in `meta`.
4. **Mirror provenance.** Record the HF commit sha (`fetch_manifest.json`), freeze
   the subset as a private Kaggle Dataset, and publish the id list.

## Rejected

| Set | Why |
|---|---|
| HiREST | In TimeLens-100K, so it is in Marlin's training data |
| COIN, YouCook2, ActivityNet | In Marlin's declared caption data |
| CrossTask | Fixed step vocabulary, no free-form captions |
| Ego4D narrations, EgoActionBench (2611.03646) | Point narrations or sub-second actions in ~20 s clips; wrong granularity |
| TACoS | Grounding queries, not a DVC protocol |

## Storage (estimate, check `disk_gb` in `fetch_manifest.json`)

The default subset is 200 videos of at most 15 minutes, re-encoded to ≤360p, ≤4 FPS, no audio. Marlin
samples at most 2 FPS, so the cap loses nothing. Expect a few GB, well within Kaggle's 20 GB.
