"""Dense captioning baseline over a dataset (Marlin or the Qwen3.5-2B control).

  python scripts/run_baseline.py --config configs/local.yaml
  python scripts/run_baseline.py --config configs/qwen_control.yaml
  python scripts/run_baseline.py --config configs/local.yaml --set video.max_frames=64 --set run.name=b2_f64
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import run_main  # noqa: E402

if __name__ == "__main__":
    run_main()
