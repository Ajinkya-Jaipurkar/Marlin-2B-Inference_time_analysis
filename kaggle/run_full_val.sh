#!/usr/bin/env bash
# Full YouCook2-val runs on Kaggle (GPU T4 x2). UNTESTED on Kaggle itself.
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
SETS=(--set "run.output_root=$RUNS")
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
    python scripts/run_baseline.py --config configs/kaggle.yaml "${SETS[@]}" \
      --set data.limit=4 --run-dir "$RUNS/smoke" --no-eval
    python - "$RUNS/smoke" <<'PY'
import json, sys, pathlib
for line in pathlib.Path(sys.argv[1], "predictions.jsonl").read_text().splitlines():
    r = json.loads(line); c = r.get("caption") or {}; p = c.get("profile") or {}
    print(r["video_id"], f'{r["duration"]:.0f}s', "events", len((r.get("systems") or {}).get("marlin", [])),
          f'{p.get("wall_s", 0):.0f}s/video', "peakMB", p.get("peak_reserved_mb"),
          "note", r.get("note"), "error", (r.get("error") or "")[:80])
PY
    ;;
  baseline)
    sharded marlin_base python scripts/run_baseline.py --config configs/kaggle.yaml "${SETS[@]}" \
      --run-dir "$RUNS/marlin_base" ;;
  method)
    sharded marlin_method python scripts/run_method.py --config configs/kaggle.yaml "${SETS[@]}" \
      --baseline "$RUNS/marlin_base" --ablate "$ABLATE" --run-dir "$RUNS/marlin_method" ;;
  control)
    sharded qwen_base python scripts/run_baseline.py --config configs/kaggle_qwen.yaml "${SETS[@]}" \
      --run-dir "$RUNS/qwen_base" ;;
  control_method)
    sharded qwen_method python scripts/run_method.py --config configs/kaggle_qwen.yaml "${SETS[@]}" \
      --baseline "$RUNS/qwen_base" --ablate "$ABLATE" --run-dir "$RUNS/qwen_method" ;;
  eval)
    for d in marlin_base marlin_method qwen_base qwen_method; do
      [[ -d "$RUNS/$d" ]] && python scripts/evaluate.py --run-dir "$RUNS/$d" "${SETS[@]}"
    done ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
