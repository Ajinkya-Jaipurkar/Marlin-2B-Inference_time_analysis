"""Model backends (imported lazily so CPU-only tools don't load transformers)."""


def load_model(cfg: dict):
    name = cfg["model"]["name"]
    if name == "marlin":
        from .marlin import MarlinModel

        return MarlinModel(cfg)
    if name == "qwen_control":
        from .hf_video_lm import HFVideoLM

        return HFVideoLM(cfg)
    if name == "wemm":
        from .wemm import WeMMVideoLM

        return WeMMVideoLM(cfg)
    raise ValueError(f"unknown model.name {name!r}")
