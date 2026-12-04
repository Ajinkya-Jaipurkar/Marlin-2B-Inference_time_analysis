# Novelty check (2026-12-04)

> **Update, same day:** the paper is now framed as an empirical study. The pilot showed self-grounding *hurts*, at −0.047 best-tIoU, n=20, provisional. That negative result, with its diagnosis (spans shrink, the two modes rarely agree), is now a main finding, not a method stage. The closest work for it is Zoom-Zero, TimeRefine and SeViLA, which zoom in or self-chain with *trained* components, and VTune, which reports that grounding is inconsistent. I found no prior DVC result showing that a small model's own grounding mode fails as a verifier for its captions. Treat that as unverified until the exact-phrase searches below are repeated.


**Verdict.** Each part of the method has close relatives, so the novelty is not in
any one stage. What I found no prior for is the combination: a
length-stratified failure analysis of a small video-LLM on DVC under its real
input budget, together with a training-free fix that uses only the same model.
That is enough for an honest arXiv paper. It is thin for a main-conference
paper. The analysis has to carry the paper, so frame it analysis-first, not as
a method paper.

The search covered arXiv, the CVF open-access site, ACL Anthology, and general
web search, about 10 targeted queries. It was not exhaustive, and DBLP and
Semantic Scholar were unreachable from the drafting environment. Repeat the
exact-phrase searches listed at the end before submission.

## Stage by stage

| Component | Closest prior work | What they do | What differs here | Novelty risk |
|---|---|---|---|---|
| Loop detection and truncation | **MMDuet (arXiv 2411.17991)**: reports repetition is "especially severe in dense video captioning", says repetition penalty is sub-optimal, fixes it by removing previous turns from the KV cache and merging adjacent identical captions (Sec. 6.2, full text read). VideoSTF (arXiv 2602.10639); Holtzman et al. 2020; Xu et al. 2022 (DITTO); CTRL repetition penalty | VideoSTF shows repetition is common in video-LLMs (up to 91% on clean video), that it is amplified by temporal perturbations, and that repetition penalties hurt grounding. It works with n-gram metrics on free-form text and does **not** study timestamped DVC output or propose truncation. | The detector is structural: start times that run backwards, or a repeated (interval, caption) pair. It is exact for DVC output and is measured on DVC metrics. | **High.** MMDuet already names the problem *for DVC* and gives a fix, so we cannot claim to identify it. What remains is: a single-pass model (MMDuet's fix needs its multi-turn format), an exact structural detector, and measuring its cost against length. This is engineering, not an idea. It is worth having only if loops are frequent and costly, which the pilot suggests: 5 of 20 videos looped. |
| Duplicate and overlap merging | MMDuet merges adjacent identical captions; ROS-DVC (arXiv 2603.11439) trains with an overlap-suppression loss; standard NMS; DenseStep2M (arXiv 2604.26565) removes redundant steps with a text LLM; PDVC's set prediction avoids duplicates by design | Generic post-processing | Nothing conceptually new | **High.** Present it as a necessary component with ablations, never as a contribution. Must also beat a "keep top-k" heuristic, or a reviewer will say the gain is just fewer predictions. |
| Local-window boundary refinement via the model's own `find` | Zoom-Zero (arXiv 2512.14273); TimeRefine (arXiv 2412.09601); SeViLA (NeurIPS 2023); VideoNarrator verifier (ICCVW 2025); TFVTG (ECCV 2024) | Zoom-Zero: RL-**trained** coarse span, then re-encoding at more tokens per frame, for grounded QA. TimeRefine: **trained** iterative offset refinement. SeViLA: localize-then-answer with one image-LM. VideoNarrator: multi-model verifier, uniform segments. TFVTG: training-free grounding with a frozen VLM. | Training-free, applied per event inside DVC, using the same 2B model, and motivated by explicit budget arithmetic: a window gets the full pixel budget. | **Medium.** I found no paper doing exactly this, but "zoom-in" is a well-known pattern. Whether it stays depends on the pilot. Note that below 384 s the window changes resolution, not frame rate. |
| Failure versus length under a fixed frame and pixel budget | VideoSTF (repetition vs 8–32 frames, roughly stable); E.T. Bench; TimeLens | Benchmarks of event-level understanding or grounding | DVC-specific, stratified by duration, with the budget formula P(T) = B / F(T) made explicit and the failure taxonomy measured per bucket | **Low-medium.** This is the most defensible contribution. |

## Do not claim

* "First to identify repetition in DVC" (MMDuet did).
* "First training-free DVC" (ZeroTA, VideoNarrator, FreeDVC).
* "Zero-shot" for Marlin on YouCook2 or ActivityNet (it trained on them).
* No arXiv paper evaluates Marlin-2B yet, which is a fact about the setting, not a contribution.

## Training-based DVC work we must cite and not compete with

VidChain (AAAI 2025), TA-Prompting (WACV 2026), PadCaptioner (arXiv 2607.02963),
Vid2Seq, PDVC, and Streaming DVC. Their numbers can be quoted as context, never
as a like-for-like comparison, because they were trained on the target datasets.

## Training-free DVC work we must position against

* ZeroTA (arXiv 2307.02682)
* VideoNarrator (ICCVW 2025)
* FreeDVC (Machine Intelligence Research 2026)
* DenseStep2M (arXiv 2604.26565, an annotation pipeline)

All of these use several large external models or ASR. The single-model, 8 GB
constraint is our real point of difference, so state it explicitly.

## Risks a reviewer will raise

1. **"Heuristic post-processing."** Mitigate with the length analysis, per-stage ablations, the Qwen3.5-2B control (do the gains transfer?), and the top-k oracle baseline.
2. **Contamination.** Marlin lists YouCook2 and ActivityNet as training sources, and possibly TimeLens for `find`. The held-out set has to carry the main claim.
3. **Sparse references.** YouCook2 averages about 8 events per video, so precision partly measures annotation density. Say so; don't re-annotate.
4. **Single model.** Running the pipeline unchanged on the Qwen control partly answers this.

## Searches to repeat before submission (exact phrases)

* "training-free" "dense video captioning" refinement
* "dense video captioning" "repetition" video LLM
* "zoom-in" OR "coarse-to-fine" "dense video captioning"
* "temporal grounding" "self-verification" OR "re-grounding" captions
* Also check: ZoomV (arXiv 2504.01407). Its page was rate-limited and not read, so it is not cited yet. It may be close to the refinement stage.

## Cross-check with the prior-work thread (2026-12-04)

Added after the parallel prior-work check ([report](https://claude.ai/artifact/RRttx91zG9pvzv7fMxh8RA)). I re-verified MMDuet (including the Sec. 6.2 text), ROS-DVC, VTune and VideoMind myself before adding them to the bib. Still to verify and add: Sketch-Ground-Refine (Deng et al., CVPR 2021), E2DVC (Wu et al., CVPR 2025), TimeExpert (2508.01699), Grounded-VideoLLM (2410.03290), and Sali4Vid (2509.04602, a ViTT reference number).
