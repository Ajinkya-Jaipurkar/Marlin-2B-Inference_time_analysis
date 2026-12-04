"""Re-score a run directory (after changing thresholds, fixing a parser, etc.).

  python scripts/evaluate.py --run-dir runs/local/baseline-20261204-120000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.cli import eval_main  # noqa: E402

if __name__ == "__main__":
    eval_main()
