#!/usr/bin/env bash
# Full runs on Kaggle (GPU T4 x2). UNTESTED on Kaggle itself.
# Dataset: DATASET=youcook2 (default, YouCook2 val) or DATASET=vidchapters
# (held-out VidChapters-7M test subset; VC=<folder made by fetch_vidchapters_hf.py>).
#
#   bash kaggle/run_full_val.sh smoke      # 4 videos, 1 GPU: check speed, NaNs, outputs FIRST
#   bash kaggle/run_full_val.sh baseline   # Marlin B0, sharded over all GPUs
#   bash kaggle/run_full_val.sh method     # stages on cached B0 (verify needs GPU)
#   bash kaggle/run_full_val.sh control    # Qwen3.5-2B B1, same input path
#   bash kaggle/run_full_val.sh control_method
#   bash kaggle/run_full_val.sh eval       # score every finished run dir (CPU + Java)
#
# Inputs come from Kaggle Datasets (read-only):
#   ANN     annotation JSON   (default: configs/kaggle.yaml data.annotations)
#   VIDEOS  folder of <id>.mp4 (default: configs/kaggle.yaml data.video_dir)
# Outputs go to $RUNS (default /kaggle/working/runs) under fixed names, so a
# re-run resumes. A Kaggle session ends after 12 h: save the run dirs as a
# Dataset version and copy them back into $RUNS before resuming.
#
# fp16 on T4: configs/kaggle.yaml turns on the NaN guard; a NaN reloads the
# model in fp32 once and retries the video (noted in the record). Attention
# falls back sdpa -> eager if the requested backend cannot load.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=${1:?stage: smoke|baseline|method|control|control_method|eval}
RUNS=${RUNS:-/kaggle/working/runs}
NGPU=${NGPU:-$(python -c "import torch; print(max(1, torch.cuda.device_count()))")}
ABLATE=${ABLATE:-"loops,loops+merge,loops+merge+verify,loops+verify,merge+verify"}
DATASET=${DATASET:-youcook2}
case "$DATASET" in
  youcook2)    CFG=configs/kaggle.yaml;             QCFG=configs/kaggle_qwen.yaml;             P="" ;;
  vidchapters) CFG=configs/kaggle_vidchapters.yaml; QCFG=configs/kaggle_qwen_vidchapters.yaml; P="vc_" ;;
  *) echo "unknown DATASET $DATASET (youcook2|vidchapters)"; exit 2 ;;
esac
SETS=(--set "run.output_root=$RUNS")
if [[ "$DATASET" == vidchapters && -n "${VC:-}" ]]; then
  SETS+=(--set "data.annotations=$VC/chapters_test.json" --set "data.video_dir=$VC/videos"
         --set "data.durations_file=$VC/durations.json"
         --set "data.ids_file=$VC/${VC_IDS:-ids_test_b0-120-300-600-900_n50_s0.txt}")
fi
[[ -n "${ANN:-}" ]] && SETS+=(--set "data.annotations=$ANN")
[[ -n "${VIDEOS:-}" ]] && SETS+=(--set "data.video_dir=$VIDEOS")
mkdir -p "$RUNS/logs"

sharded() {  # sharded <name> <cmd...>: one process per GPU, wait for all
  local name=$1; shift
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i "$@" --shard "$i/$NGPU" > "$RUNS/logs/$name.shard$i.log" 2>&1 &
    pids+=($!)
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  tail -n 3 "$RUNS"/logs/"$name".shard*.log
  return $rc
}

case "$STAGE" in
  smoke)
    python scripts/run_baseline.py --config "$CFG" "${SETS[@]}" \
      --set data.limit=4 --run-dir "$RUNS/${P}smoke" --no-eval
    python - "$RUNS/${P}smoke" <<'PY'
import json, sys, pathlib
recs = {}
for line in pathlib.Path(sys.argv[1], "predictions.jsonl").read_text().splitlines():
    r = json.loads(line); recs[r["video_id"]] = r   # later lines (retries) win
for r in recs.values():
    c = r.get("caption") or {}; p = c.get("profile") or {}
    print(r["video_id"], f'{r["duration"]:.0f}s', "events", len((r.get("systems") or {}).get("marlin", [])),
          f'{p.get("wall_s", 0):.0f}s/video', "peakMB", p.get("peak_reserved_mb"),
          "note", r.get("note"), "error", (r.get("error") or "")[:160])
bad = [v for v, r in recs.items() if r.get("error") or not (r.get("systems") or {}).get("marlin")]
if bad:
    sys.exit(f"SMOKE FAILED: {len(bad)}/{len(recs)} videos errored or produced no events. "
             "Do not start the full run; send this output.")
print("SMOKE OK")
PY
    ;;
  baseline)
    sharded ${P}marlin_base python scripts/run_baseline.py --config "$CFG" "${SETS[@]}" \
      --run-dir "$RUNS/${P}marlin_base" ;;
  method)
    sharded ${P}marlin_method python scripts/run_method.py --config "$CFG" "${SETS[@]}" \
      --baseline "$RUNS/${P}marlin_base" --ablate "$ABLATE" --run-dir "$RUNS/${P}marlin_method" ;;
  control)
    sharded ${P}qwen_base python scripts/run_baseline.py --config "$QCFG" "${SETS[@]}" \
      --run-dir "$RUNS/${P}qwen_base" ;;
  control_method)
    sharded ${P}qwen_method python scripts/run_method.py --config "$QCFG" "${SETS[@]}" \
      --baseline "$RUNS/${P}qwen_base" --ablate "$ABLATE" --run-dir "$RUNS/${P}qwen_method" ;;
  eval)
    for d in marlin_base marlin_method qwen_base qwen_method; do
      if [[ -d "$RUNS/$P$d" ]]; then python scripts/evaluate.py --run-dir "$RUNS/$P$d" "${SETS[@]}"; fi
    done ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
