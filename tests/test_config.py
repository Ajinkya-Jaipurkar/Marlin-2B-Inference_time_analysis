import os
import sys

import pytest

from mdvc.config import REPO_ROOT, apply_video_env, load_config


def test_profiles_resolve():
    cfg = load_config(REPO_ROOT / "configs/qwen_control.yaml", ["video.max_frames=64", "data.limit=3"])
    assert cfg["model"]["name"] == "qwen_control"
    assert cfg["model"]["dtype"] == "bfloat16"         # from local.yaml
    assert cfg["video"]["max_frames"] == 64             # override
    assert cfg["eval"]["tiou_thresholds"] == [0.3, 0.5, 0.7, 0.9]  # from base
    assert not cfg["data"]["annotations"].startswith("~")
    k = load_config(REPO_ROOT / "configs/kaggle.yaml")
    assert k["model"]["dtype"] == "float16"


def test_video_env(monkeypatch):
    if "transformers" in sys.modules:
        pytest.skip("transformers already imported in this process")
    cfg = load_config(REPO_ROOT / "configs/base.yaml", ["video.max_frames=32"])
    env = apply_video_env(cfg)
    assert os.environ["FPS_MAX_FRAMES"] == "32" and env["VIDEO_MAX_PIXELS"] == "200704"
