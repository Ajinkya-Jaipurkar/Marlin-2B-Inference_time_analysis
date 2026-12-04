# Held-out DVC evaluation sets for Marlin-2B (checked 2026-12-04)

Every number below is quoted from the cited source; nothing about the HF ViTT
mirror is verified until `scripts/fetch_vitt_hf.py audit` has been run (this
environment could not reach Hugging Face or YouTube directly).

## Marlin-2B declared training data (model card)

Caption mode: ActivityNet, LSMDC, YouCook2, COIN, GOT-10k/LaSOT (dense captions
from Gemini). Also: Charades, Charades-Ego, TREC-VTT, WebVid-10M, HC-STVG,
VidSTG, TimeLens(-100K). TimeLens-100K itself samples CosMo-Cap,
InternVid-VTime, DiDeMo, QuerYD, **HiREST** "etc." (TimeLens paper, 2512.14698).
Qwen3.5's / Qwen3-VL's video data are not itemised (Qwen3-VL report 2511.21631
names no DVC dataset), so no set can be called "unseen by the backbone".

## Verdicts

| Set | Declared in Marlin data? | Fit for DVC | Videos obtainable | Verdict |
|---|---|---|---|---|
| **ViTT** (Huang 2020) | No. Its *train* split is in TimeIT (TimeChat) | Timestamped segments, 2-3 references on dev/test, ~250 s avg (Vid2Seq) so almost all > Marlin's 2-min sweet spot | Official GCS: 403 AccessDenied. HF mirror `WHB139426/vitt`: annotations (5.03 MB) + 4 zips (~120 GB), third party, no card. YouTube via YT-8M id lookup: blocked from datacenter IPs | **Primary held-out set** |
| **VidChapters-7M test** | No | 8.2K test videos, avg 1,354 s, 8.3 chapters, 5.4 words/title (VidChapters paper) | YouTube only; download on a residential connection, upload a 360p subset as a private Kaggle dataset | **Secondary: long-video stress test** (~100 videos) |
| HiREST | **Yes** (via TimeLens-100K) | Step captions with bounds | — | Reject (contaminated) |
| YouCook2, ActivityNet | **Yes** | Standard | — | In-distribution reference only |
| COIN | **Yes** | Steps | — | Reject |
| CrossTask | No | Fixed step vocabulary, no free-form captions | YouTube | Reject |
| Ego4D narrations / EgoActionBench (2611.03646) | Charades-Ego is in | Point narrations / sub-second actions in ~20 s clips | Licence form | Reject (wrong granularity) |
| TACoS | No (not checked in Qwen) | Grounding queries, not a DVC protocol | MPII-hosted, no YouTube | Optional tertiary, not recommended |

## ViTT facts (sources)

* README (google-research-datasets/Video-Timeline-Tags-ViTT): 8,169 videos;
  5,840 annotated once; 12,461 annotation sets; 276 videos with >3 sets (excluded
  from the paper's splits); train = 1 set, dev/test = random split of 2-3 set videos.
* Paper (arXiv 2011.11760): 7.1 segments/video (max 19), 2.97 words/tag,
  56,027 unique tags, 88,455 segments; tags lower-cased, top tags standardised (Table 6).
* Vid2Seq (2302.14115): 5,476 / 1,102 / 1,094 train/val/test after removing
  videos no longer on YouTube; 250 s average.
* The official `dev_id.txt` / `test_id.txt` are not downloadable, and the HF mirror has
  no split files. We therefore evaluate on **dev U test** (`split: multi`, all
  2-3-set videos), which is held out as a whole for a training-free method, and
  publish the frozen id list. Expected size if the mirror matches the README:
  8,169 - 5,840 - 276 = 2,053 (to be confirmed by `audit`).

## Caveats to carry into the paper

1. **Caption style mismatch.** ViTT references are ~3-word tags ("intro", "mixing
   flour"); Marlin writes sentences. CIDEr/METEOR/SODA_c will mostly measure style.
   Report localisation P/R/F1 at tIoU as the primary ViTT metric, and either
   (a) a tag-style prompt as a control, or (b) caption metrics only as secondary.
2. **Mirror provenance.** Third-party upload; check annotation counts and pin the
   HF commit sha (`audit.json: hf_commit`) in the paper.
3. **Backbone contamination is unknowable.** Say "not in Marlin's declared
   training data", never "unseen".
4. Optional: check ViTT/VidChapters ids against TimeLens-100K video ids (it
   includes YouTube-sourced InternVid/CosMo-Cap clips).
