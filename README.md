# Marlin-2B inference-time DVC analysis

Training-free, inference-time dense video captioning (DVC) experiments on
[NemoStation/Marlin-2B](https://huggingface.co/NemoStation/Marlin-2B), a Qwen3.5-2B
fine-tune. Stage 1 = honest zero-shot baselines + a pilot that tests whether
Marlin's own `find` (grounding) mode, run on a short local window, gives better
event boundaries than its `caption` mode.

> **Status.** Scaffold only. Config, parsing, data loaders, metrics, failure
> taxonomy and the pilot's control flow are covered by CPU tests (19 passing,
> stub model). **Nothing here has run against real Marlin or Qwen weights yet.**
> See "Untested" below before trusting any number.

## Layout

```
configs/            base.yaml + profiles: local, kaggle, qwen_control, pilot, vitt
src/mdvc/
  config.py         YAML `extends:` + `--set a.b=c` overrides; exports video env vars
  models/marlin.py  Marlin .caption()/.find() wrapper: time, VRAM, re-parse, dropped lines
  models/hf_video_lm.py  generic chat-template + generate path (Qwen3.5-2B control)
  data/             youcook2.py, vitt.py (multi-reference), base.py (lookup, durations, filters)
  metrics/dvc_eval.py   vendored Vid2Seq/Scenic evaluator (Apache-2.0), unchanged logic
  metrics/api.py    per-video SODA_c / CIDEr / METEOR / P-R@tIoU + bootstrap CIs, duration buckets
  failures.py       automatic failure taxonomy + CSV for human labels
  cli.py            run + evaluate
scripts/
  run_baseline.py   dataset -> predictions.jsonl -> metrics.json, failures.jsonl, annotate.csv
  evaluate.py       re-score a run dir
  pilot_boundary.py caption-mode vs find-mode (global and local window) boundaries
  inspect_marlin.py env + model checks: kernels, prompts, frames, timestamp tokens, determinism
  download_videos.py, resolve_yt8m_ids.py
kaggle/setup.sh     Kaggle bootstrap
tests/              CPU tests (pytest)
```

## Setup (Ubuntu, RTX 5060 Laptop 8 GB)

`uv.lock` pins the stack (torch 2.15.0 from PyPI, a CUDA 13.2 build that supports
Blackwell sm_120; transformers 5.26.0; accelerate; flash-linear-attention 0.6.1).

```bash
sudo apt install ffmpeg default-jre-headless   # ffmpeg for clips, Java for METEOR/PTB tokenizer
uv sync --extra fast     # everything + flash-linear-attention (pure-Python Triton kernels)
uv run pytest -q         # CPU tests, ~1 min (Java startup dominates)
huggingface-cli login    # accept the Marlin-2B terms on its HF page first
```

Always sync with `--extra fast`: a plain `uv sync` removes the kernels again.

Kernels, per Gated DeltaNet component (transformers falls back per function):

| Package | Status | Why |
|---|---|---|
| `flash-linear-attention` (`fla`) | **needed** | delta-rule recurrence; the torch fallback is slow and memory-hungry |
| `causal-conv1d` | optional | short depthwise conv; torch fallback is cheap. No wheel for torch 2.15, needs local nvcc 13.2 (`uv sync --extra fast --extra conv`), or set `model.use_kernels: true` + `uv pip install kernels` to fetch a prebuilt one from the HF kernels hub |
| `flash-attn` | not used | we run `attn_implementation: sdpa` |

PyCharm: point the interpreter at `.venv/bin/python`, mark `src` as Sources Root.

Then run the environment check on one 30 s clip and one 6-minute video:

```bash
uv run python scripts/inspect_marlin.py --config configs/local.yaml --video clip30s.mp4 --determinism
uv run python scripts/inspect_marlin.py --config configs/local.yaml --video six_min.mp4
```

Copy the exact `find` prompt it prints into `configs/base.yaml: model.find_prompt`
(only the Qwen control uses it; our copy is partly reconstructed).

## Data

| Dataset | Annotations | Split used | Notes |
|---|---|---|---|
| YouCook2 | `youcookii_annotations_trainval.json` from the YouCook2 site | validation (457) | **Possibly contaminated**: Marlin lists YouCook2 as a training source, split unknown |
| ViTT | `ViTT-annotations.json` + `test_id.txt` | test (1,094) | Best held-out candidate. As of 2026-12-04 the official GCS links return AccessDenied; a third-party HF copy exists (`datasets/WHB139426/vitt`), verify counts before use |

```bash
uv pip install yt-dlp
python scripts/download_videos.py --youcook2 ~/data/youcook2/youcookii_annotations_trainval.json \
    --split validation --video-dir ~/data/youcook2/videos --limit 50
python scripts/resolve_yt8m_ids.py --ids ~/data/vitt/test_id.txt --out ~/data/vitt/test_yt.json
python scripts/download_videos.py --map ~/data/vitt/test_yt.json --video-dir ~/data/vitt/videos
```

Many videos are gone from YouTube. Always report the exact N and keep the
`video_ids` list each run writes to `manifest.json`.

## Running

```bash
# B0: Marlin, default sampling (2 FPS, <=240 frames, ~448x448)
uv run python scripts/run_baseline.py --config configs/local.yaml
# B1: Qwen3.5-2B control, same prompt and sampling
uv run python scripts/run_baseline.py --config configs/qwen_control.yaml
# B2: frame budget (env vars are read at import, so one process per setting)
uv run python scripts/run_baseline.py --config configs/local.yaml --set video.max_frames=64 --set run.name=b2_f64
# Pilot, reusing B0's coarse captions so only find() calls cost GPU time
uv run python scripts/pilot_boundary.py --config configs/pilot.yaml \
    --coarse-from runs/local/baseline-<stamp>/predictions.jsonl
```

Each run dir holds `config.resolved.yaml`, `manifest.json` (git commit, package
versions, GPU, video ids), `predictions.jsonl` (raw text + parsed events +
per-call time/VRAM), `metrics.json`, `per_video.<system>.jsonl`,
`failures.jsonl` and `annotate.csv`. Runs resume: rerun with `--run-dir` after a crash.

## Metrics

Vid2Seq's evaluator (vendored from Scenic, Apache-2.0), scored with the COCO
`pycocoevalcap` CIDEr/METEOR:

* **CIDEr, METEOR**: legacy tIoU-matched protocol, averaged over tIoU {0.3, 0.5, 0.7, 0.9}, per video then mean.
* **SODA_c**: METEOR-based, one-to-one order-preserving matching; penalises redundant and unreferenced events.
* **Localisation P/R** at each threshold and their mean; F1 of the means.
* 95% bootstrap CIs over videos; results also split by duration (120 s = where the 240-frame cap starts thinning frames).
* Videos with zero parsed events score 0 and stay in the denominator.

The official SODA code (fujiso/SODA) is under an NTT evaluation-only licence, so it
is not vendored. If you want to cross-check, clone it separately and compare on a run.

## Pilot decision rule (pre-registered)

`pilot_summary.json` reports the paired per-event gain in best tIoU-to-GT of
`find_local` over `caption`, with a video-clustered bootstrap CI, for videos
<= 120 s and > 120 s. The coarse-to-fine hypothesis survives only if the CI
excludes 0 on long videos and short videos are not hurt. `find_global`
separates "find mode is better" from "the local window is better". If neither
holds, switch to the frame-sampling study.

## Memory on 8 GB

Weights are ~5.45 GB on disk. Defaults produce ~23.5K visual tokens. If you OOM,
lower `video.max_pixels` (e.g. 100352) before `video.max_frames`, and record the
setting. Always `attn_implementation: sdpa`; eager attention materialises a
24K x 24K score matrix. Measured VRAM per call is in each predictions record
(`profile.peak_reserved_mb`).

## Untested (be explicit about this in any write-up)

* Real model calls: `models/marlin.py` follows the model card's documented
  `caption()`/`find()` signatures; `models/hf_video_lm.py` follows the
  Qwen3-VL `qwen-vl-utils` pattern. Both are unverified against real weights.
* Our re-parser vs Marlin's native parse: disagreements are logged per video
  (`profile.extra.parser_disagreement`).
* Kaggle T4: fp16 for Qwen3.5 may overflow; the fast DeltaNet kernels may not
  build on sm_75. Measure seconds/video on 3 videos before spending GPU hours.
* `video.sampled_frames` is an approximation of qwen-vl-utils' logic; use the
  real `video_grid_thw` from `inspect_marlin.py`.
