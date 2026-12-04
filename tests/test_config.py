from mdvc.config import REPO_ROOT, load_config


def test_profiles_resolve():
    cfg = load_config(REPO_ROOT / "configs/qwen_control.yaml", ["video.max_frames=64", "data.limit=3"])
    assert cfg["model"]["name"] == "qwen_control"
    assert cfg["model"]["dtype"] == "bfloat16"         # from local.yaml
    assert cfg["video"]["max_frames"] == 64             # override
    assert cfg["eval"]["tiou_thresholds"] == [0.3, 0.5, 0.7, 0.9]  # from base
    assert not cfg["data"]["annotations"].startswith("~")
    k = load_config(REPO_ROOT / "configs/kaggle.yaml")
    assert k["model"]["dtype"] == "float16"


def test_predict_grid_matches_measured_marlin_input():
    """229 s 854x480 @23.976 clip, measured on the laptop with Marlin's native
    processor: video_grid_thw [229, 10, 18] (458 frames at 160x288)."""
    from mdvc.video import predict_grid, video_settings

    vs = video_settings(load_config(REPO_ROOT / "configs/base.yaml"))
    g = predict_grid(229.062167, 23.976023976023978, 480, 854, vs)
    assert g["grid_thw"] == [229, 10, 18] and g["frames"] == 458
    assert (g["frame_h"], g["frame_w"]) == (160, 288)
    # frames stop growing at 768 (384 s); a 10-min video is sampled sparser
    assert predict_grid(600, 30, 480, 854, vs)["frames"] == 768


def test_kaggle_profiles():
    q = load_config(REPO_ROOT / "configs/kaggle_qwen.yaml")
    assert q["model"]["name"] == "qwen_control" and q["model"]["dtype"] == "float16"
    assert q["model"]["nan_guard"] is True and q["model"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert q["method"]["verify"]["rule"] == "agreement"
