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
configs/            base.yaml + profiles: local, kaggle, qwen_control, pilot, vitt, vidchapters, kaggle_vidchapters
src/mdvc/
  config.py         YAML `extends:` + `--set a.b=c` overrides; exports video env vars
  models/marlin.py  Marlin .caption()/.find() wrapper: time, VRAM, re-parse, dropped lines
  models/hf_video_lm.py  generic chat-template + generate path (Qwen3.5-2B control)
  data/             youcook2.py, vidchapters.py, vitt.py (multi-reference), base.py
  metrics/dvc_eval.py   vendored Vid2Seq/Scenic evaluator (Apache-2.0), unchanged logic
  metrics/api.py    per-video SODA_c / CIDEr / METEOR / P-R@tIoU + bootstrap CIs, duration buckets
  failures.py       automatic failure taxonomy + CSV for human labels
  cli.py            run + evaluate
scripts/
  run_baseline.py   dataset -> predictions.jsonl -> metrics.json, failures.jsonl, annotate.csv
  evaluate.py       re-score a run dir
  pilot_boundary.py caption-mode vs find-mode (global and local window) boundaries
  inspect_marlin.py env + model checks: kernels, prompts, frames, timestamp tokens, determinism
  download_videos.py, resolve_yt8m_ids.py, fetch_vidchapters_hf.py (VidChapters test audit + subset fetch)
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
| VidChapters-7M | `chapters_test.json` from the Chapter-Llama HF release (`scripts/fetch_vidchapters_hf.py`) | test, duration-stratified <=15 min (frozen via `ids_file`) | **Primary held-out set**: not in Marlin's declared data; references are uploader chapters (speech-driven, coarse), see [docs/eval_datasets.md](docs/eval_datasets.md) |
| ViTT | `ViTT-annotations.json` | dev U test (`split: multi`) | Not currently obtainable (official file AccessDenied, HF mirror deleted 2026-12-04); loader kept |

```bash
python scripts/download_videos.py --youcook2 data/youcook2/youcookii_annotations_trainval.json \
    --split validation --video-dir data/youcook2/videos --limit 50
```

VidChapters-7M test (videos come from the Chapter-Llama HF release, so no YouTube
download is needed; YouTube blocks most datacenter IPs):

```bash
uv sync --extra data        # or: pip install huggingface_hub
python scripts/fetch_vidchapters_hf.py audit --root data/vidchapters   # counts + video availability
python scripts/fetch_vidchapters_hf.py fetch --root data/vidchapters   # 4 duration buckets x 50, <=360p, <=4 FPS
uv run python scripts/run_baseline.py --config configs/vidchapters.yaml  # or configs/kaggle_vidchapters.yaml
```

Many videos are gone from YouTube. Always report the exact N and keep the
`video_ids` list each run writes to `manifest.json`.

## Running

```bash
# B0: Marlin, default sampling (2 FPS, <=240 frames, ~448x448)
uv run python scripts/run_baseline.py --config configs/local.yaml
# B1: Qwen3.5-2B control, same prompt and sampling
uv run python scripts/run_baseline.py --config configs/qwen_control.yaml
# B2: input budget (applies to both models; recorded in manifest.json)
uv run python scripts/run_baseline.py --config configs/local.yaml --set video.total_pixels=12582912 --set run.name=b2_px12m
# Pilot, reusing B0's coarse captions so only find() calls cost GPU time
uv run python scripts/pilot_boundary.py --config configs/pilot.yaml \
    --coarse-from runs/local/baseline-<stamp>/predictions.jsonl
```

Java is required for scoring (METEOR, the PTB tokenizer and therefore SODA_c).
`run_baseline.py` and `pilot_boundary.py` check for it before loading the model;
use `--no-eval` on `run_baseline.py` to run inference without it and score later.

Resuming and re-scoring:

```bash
# continue an interrupted run (skips videos already in predictions.jsonl)
uv run python scripts/run_baseline.py --config configs/local.yaml --run-dir runs/local/baseline-<stamp>
# score an existing run without re-running the model
uv run python scripts/evaluate.py --run-dir runs/local/baseline-<stamp>
```
Without `--run-dir`, `run_baseline.py` starts a fresh run directory and runs inference again.

Each run dir holds `config.resolved.yaml`, `manifest.json` (git commit, package
versions, GPU, video ids, the video processor's defaults and the settings
applied), `predictions.jsonl` (raw text + parsed events + per-call time/VRAM +
the real `video_input`: grid, frames, frame size, visual tokens), `metrics.json`, `per_video.<system>.jsonl`,
`failures.jsonl` and `annotate.csv`. Runs resume: rerun with `--run-dir` after a crash.

## Method (training-free, `src/mdvc/method`)

Three stages, each switchable and run in any order by `scripts/run_method.py` on a
cached baseline run, so ablations never re-caption:

| Stage | What it does | Cost | Key settings (`configs/base.yaml: method`) |
|---|---|---|---|
| `loops` | Cuts generation loops in emission order: start time jumps back (restart), an earlier event recurs (tIoU + caption similarity), one caption walks along the timeline (stall), and two content-only rules that ignore timestamps: the same caption repeats more than `text_max_repeats` times (text_repeat), or a run of `block_len` captions repeats (block_repeat, cut at the start of the repeated run). Both are off by default: on the 20 dev videos they lowered SODA_c (1.95 vs 2.59). Truncate at the first firing, or drop only offenders. Clamps to the video length. | CPU | `mode`, `restart_delta`, `recur_tiou`, `recur_sim`, `stall_*`, `text_sim`, `text_max_repeats`, `block_len`, `block_sim` |
| `merge` | Temporal NMS plus caption-similarity merging of duplicates; optional adjacent merge. | CPU | `tau`, `sigma`, `max_gap`, `span` (union/mean), `caption` (longer/first) |
| `verify` | Self-verification: re-grounds each event with the model's own `find()` on a local window (native 2 FPS, the pixel budget spent on the window). Keeps the refined span only under a rule: `valid`, `agreement` with the caption span, or `consistency` across two window sizes. Can drop events `find()` cannot ground. | 1-2 `find()` calls per event | `pad_*`, `rule`, `min_agreement`, `min_consistency`, `drop_ungrounded`, `total_pixels` |

```bash
uv run python scripts/run_method.py --config configs/local.yaml \
    --baseline runs/local/baseline-<stamp> \
    --ablate "loops,loops+merge,loops+merge+verify,loops+verify"
```

Each video's record keeps `raw` plus one system per combination, a per-stage log
of what fired and why (`method_log`), and GPU seconds per combination
(`cost_s.<combo>.standalone`). `find()` calls are cached across combinations.
Tune thresholds on a dev split only.

Decoding baselines for comparison use the same baseline runner:
`--set model.generation_kwargs.repetition_penalty=1.1`,
`--set model.generation_kwargs.no_repeat_ngram_size=4`, or
`--set model.loop_stop=true` (stop decoding when the loop detector fires).

### Offline analysis (CPU + Java, no GPU)

Every video these scripts touch becomes a **dev** video: report test numbers only
on videos not used here.

```bash
# loop thresholds (content rules) and merge thresholds (tau 0.1-0.5 x sigma),
# swept on the 20-video dev baseline; merge runs after the configured loop stage
# and also counts candidate duplicate pairs (does merge have anything to act on?)
uv run python scripts/sweep_posthoc.py --stage loops --config configs/local.yaml --baseline runs/local/baseline-<stamp>
uv run python scripts/sweep_posthoc.py --stage merge --config configs/local.yaml --baseline runs/local/baseline-<stamp> \
    [--set method.loops.<k>=<v> ...] [--embedding]

# decoding-time fixes vs post-hoc cutting, one paired table (same videos, deltas vs the first)
uv run mdvc-run --config configs/local.yaml --set data.ids_file=<dev ids> --set model.generation_kwargs.repetition_penalty=1.1
uv run mdvc-run --config configs/local.yaml --set data.ids_file=<dev ids> --set model.generation_kwargs.no_repeat_ngram_size=4
uv run mdvc-run --config configs/local.yaml --set data.ids_file=<dev ids> --set model.loop_stop=true
uv run python scripts/compare_runs.py --sys greedy=runs/local/baseline-<stamp> \
    --sys rep1.1=<run> --sys ngram4=<run> --sys loopstop=<run> --sys posthoc=runs/local/method-<stamp>:loops

# why verify hurts: span shrink, window-edge answers, tIoU(find, caption),
# per-event distance to the reference (coarse vs find), and min_agreement
# 0 / 0.1 / 0.3 / 0.5 / never replayed on the logged answers (no new find() calls),
# using the run's own saved settings (manifest), not the current defaults
uv run python scripts/diagnose_verify.py --run-dir runs/local/method-<stamp>
```

**Kaggle (full YouCook2 val, T4 x2):** `kaggle/full_val.ipynb` drives
`kaggle/run_full_val.sh` (`smoke`, `baseline`, `method`, `control`,
`control_method`, `eval`). It runs one process per GPU (`--shard i/n`, same run dir), fp16 with
a NaN guard that reloads in fp32 once on non-finite logits, and attention
fallback sdpa -> eager. The Qwen3.5-2B control uses `configs/kaggle_qwen.yaml`.

**Kaggle, held-out VidChapters-7M (T4 x2):** `kaggle/vidchapters.ipynb` fetches the
200-video test subset (50 per duration bucket) and runs the same stages with
`DATASET=vidchapters` (run dirs prefixed `vc_`; Qwen control via
`configs/kaggle_qwen_vidchapters.yaml`).

## Metrics

Vid2Seq's evaluator (vendored from Scenic, Apache-2.0), scored with the COCO
`pycocoevalcap` CIDEr/METEOR:

* **CIDEr, METEOR**: legacy tIoU-matched protocol, averaged over tIoU {0.3, 0.5, 0.7, 0.9}, per video then mean.
* **SODA_c**: METEOR-based, one-to-one order-preserving matching; penalises redundant and unreferenced events.
* **Localisation P/R** at each threshold and their mean; F1 of the means.
* 95% bootstrap CIs over videos; results also split by duration: 0/60/120/240/384 s (see "Video input").
* Videos with zero parsed events score 0 and stay in the denominator.

The official SODA code (fujiso/SODA) is under an NTT evaluation-only licence, so it
is not vendored. If you want to cross-check, clone it separately and compare on a run.

## Pilot decision rule (pre-registered)

`pilot_summary.json` reports the paired per-event gain in best tIoU-to-GT of
`find_local` over `caption`, with a video-clustered bootstrap CI, overall and per
duration bucket. The coarse-to-fine hypothesis survives only if the CI excludes 0
on the >= 120 s buckets and the < 60 s bucket is not hurt. Each event also logs
the pixels per frame of the full video vs the window, since that, not frame
rate, is what the window changes below 384 s. `find_global`
separates "find mode is better" from "the local window is better". If neither
holds, switch to the frame-sampling study.

## Video input (what the models actually see)

Both models get their frames from the transformers Qwen3-VL video processor via
`processor.apply_chat_template`, the route Marlin's native `caption()`/`find()`
use, with `configs/base.yaml: video` applied explicitly. Defaults equal Marlin's
`processor_config.json`: 2 FPS, at most 768 frames, and a pixel budget of
25,165,824 over **all** frames together.

| Video length | Frames | Per-frame resolution | Visual tokens |
|---|---|---|---|
| up to 384 s | duration x 2 | falls as length grows (budget / frames) | roughly flat, ~10-12K |
| over 384 s | 768 (sparser than 2 FPS) | at the floor for 768 frames | ~12K |

Example, measured: a 229 s 854x480 clip gives grid [229, 10, 18] = 458 frames at
160x288, 10,305 visual tokens. So length costs **resolution** first and frame
rate only past 384 s. `mdvc.video.predict_grid` reproduces the processor's
arithmetic (tested against that measurement); every call also logs the real grid.
`scripts/inspect_marlin.py --fidelity` checks our shared path reproduces Marlin's
native `caption()` byte for byte. The qwen-vl-utils env vars (`FPS_MAX_FRAMES`,
`VIDEO_MAX_PIXELS`) have no effect on this path and are no longer used.

## Memory on 8 GB

Weights are ~5.45 GB on disk. Defaults give ~10-12K visual tokens whatever the
length. If you OOM, lower `video.total_pixels` (e.g. 12,582,912 halves the
tokens) and record it; it applies to both models. Always `attn_implementation:
sdpa`. Measured VRAM per call is in each predictions record
(`profile.peak_reserved_mb`).

## WeMM-Video-2B (third model, same backbone)

`tencent/WeMM-Video-2B` (bf16, not the GGUF) shares Qwen3.5-2B's text and vision
architecture; it is a general omni-modal model with no dense-captioning or
timestamp claims and undisclosed training data. `model.name: wemm` feeds video
only (no soundtrack) with the same prompt, greedy decoding and video spec
(2 FPS, up to 768 frames, 25.2M pixel budget) as Marlin and the Qwen control.
Its remote code needs `transformers==5.2.0` (upstream pin): under the 5.7+ that
Marlin needs it fails at load (`apply_rotary_pos_emb is not decorated with
@use_kernel_forward_from_hub`). So WeMM runs from a separate `.venv-wemm` with
only transformers overridden; everything else is this project. The checkpoint
and its remote code are pinned by `model.revision` in `configs/wemm*.yaml`.

```bash
uv venv .venv-wemm
uv pip install --python .venv-wemm --override envs/wemm-overrides.txt -e . scipy soundfile librosa   # audio stack WeMM imports even for video
.venv-wemm/bin/python -c "import transformers; print(transformers.__version__)"   # 5.2.0
# smoke test: 5 YouCook2 videos
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-wemm/bin/python scripts/run_baseline.py --config configs/wemm.yaml --set data.limit=5 --set run.name=wemm_smoke
# full runs (laptop)
.venv-wemm/bin/python scripts/run_baseline.py --config configs/wemm.yaml --set data.limit=null
.venv-wemm/bin/python scripts/run_baseline.py --config configs/wemm_htstep.yaml
```
The audio branch (Whisper encoder + Q-Former, ~1.3 GB) is unloaded after loading
(`model.drop_audio: true`, recorded in the manifest); without that 8 GB OOMs.
Scoring and the post-hoc analysis scripts run in the main env (`uv run ...`) as usual.

## Untested (be explicit about this in any write-up)

* Real model calls: the shared input path (`models/hf_video_lm.py`) is written
  against transformers 5.26's processor API but not yet run on weights. Run
  `inspect_marlin.py --fidelity` before any experiment.
* Our re-parser vs Marlin's native parse: disagreements are logged per video
  (`profile.extra.parser_disagreement`).
* Kaggle T4: fp16 for Qwen3.5 may overflow; the fast DeltaNet kernels may not
  build on sm_75. Measure seconds/video on 3 videos before spending GPU hours.
* The method stages, runner, sharding and Kaggle scripts are tested on CPU with
  stub models only; nothing in `kaggle/` has run on Kaggle yet.
* `predict_grid` is checked against one measured clip; the logged real grid is
  authoritative.
