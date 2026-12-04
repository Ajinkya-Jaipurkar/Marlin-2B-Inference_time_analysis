"""Model backends. Import lazily: transformers must not load before the video
env vars are set (see mdvc.config.apply_video_env)."""


def load_model(cfg: dict):
    name = cfg["model"]["name"]
    if name == "marlin":
        from .marlin import MarlinModel

        return MarlinModel(cfg)
    if name == "qwen_control":
        from .hf_video_lm import HFVideoLM

        return HFVideoLM(cfg)
    raise ValueError(f"unknown model.name {name!r}")
