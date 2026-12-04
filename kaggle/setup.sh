#!/usr/bin/env bash
# Kaggle notebook bootstrap (GPU T4 x2, internet ON). UNTESTED end to end.
#   !git clone https://github.com/Ajinkya-Jaipurkar/Marlin-2B-Inference_time_analysis.git repo
#   !bash repo/kaggle/setup.sh
#   !cd repo && python scripts/run_baseline.py --config configs/kaggle.yaml
# Notes
#  * T4 = sm_75: no bf16 -> configs/kaggle.yaml uses float16. Watch for NaN/garbage.
#  * Marlin needs torch>=2.11; Kaggle's preinstalled torch is likely older, so we
#    install a cu128 build. If the import of fla / causal_conv1d fails, it runs
#    on the slow path; measure seconds/video before committing GPU hours.
#  * Both T4s: kaggle/run_full_val.sh runs one process per GPU with --shard i/n.
#  * HF login for the gated repo: add a Kaggle secret HF_TOKEN, then
#    from kaggle_secrets import UserSecretsClient; import os
#    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q "torch>=2.11.0" torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -q -e .   # torch already satisfied by the cu128 install above
pip install -q "flash-linear-attention>=0.3" || \
  echo "WARN: flash-linear-attention not installed; expect the slow, memory-hungry DeltaNet fallback"
which java >/dev/null || (apt-get -qq update && apt-get -qq install -y default-jre-headless)
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("transformers", transformers.__version__)
for m in ("fla",):
    try:
        __import__(m); print(m, "OK")
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
PY
