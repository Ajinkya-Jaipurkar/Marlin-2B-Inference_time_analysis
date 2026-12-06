"""Tencent WeMM-Video-2B (Qwen3.5 text + vision tower, plus a Whisper audio branch).

Same prompt, decoding and video spec as Marlin and the Qwen control. WeMM's
processor takes video sampling per message (fps, max_frames, total_pixels
inside the content item) instead of through video_processor attributes, so
only the video plumbing differs from HFVideoLM. Video only: the content type
is "video", not "video_audio", so the soundtrack is never fed (the other two
models cannot hear either).

Upstream pins transformers==5.2.0 for the remote code; this repo uses >=5.7.
Smoke-test on 5 videos first (README: WeMM-Video-2B).
"""

from __future__ import annotations

import re
from contextlib import contextmanager

from .hf_video_lm import HFVideoLM

# Keys WeMM's processor reads from a video content item (upstream example and
# processor_config.json wemm_defaults).
SAMPLING_KEYS = ("fps", "min_frames", "max_frames", "total_pixels", "min_pixels")


def video_item(path: str, video: dict, keys=SAMPLING_KEYS) -> dict:
    """The message content item for one video; None-valued settings are left
    to the checkpoint's wemm_defaults (and recorded as such)."""
    item = {"type": "video", "video": str(path)}
    for k in keys:
        v = video.get(k)
        if v is not None:
            item[k] = v
    return item


AUDIO_PATTERN = r"whisper|qformer|bert|audio"


def drop_audio_modules(model, pattern: str = AUDIO_PATTERN) -> dict:
    """Replace the audio branch (Whisper encoder + Q-Former) with nn.Identity.

    Video-only input never calls it, and on 8 GB it is the difference between
    fitting and OOM (~0.65B params, ~1.3 GB in bf16). Matches the outermost
    submodules whose class or attribute name fits `pattern`; returns what was
    dropped so the manifest records it.
    """
    import torch

    rx = re.compile(pattern, re.I)
    dropped, n_params = [], 0
    for name, mod in list(model.named_modules()):
        if not name or any(name.startswith(d + ".") for d in dropped):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if rx.search(type(mod).__name__) or rx.search(leaf):
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            n_params += sum(p.numel() for p in mod.parameters())
            setattr(parent, leaf, torch.nn.Identity())
            dropped.append(name)
    if dropped and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"dropped": dropped, "dropped_params": n_params}


class WeMMVideoLM(HFVideoLM):
    def load_weights(self, dtype: str) -> None:
        super().load_weights(dtype)
        if self.cfg["model"].get("drop_audio", True):
            self.load_notes["audio"] = drop_audio_modules(self.model)
            print(f"[model] audio branch: {self.load_notes['audio']}")

    def configure_video_processor(self) -> dict:
        from ..video import video_settings

        self.video = video_settings(self.cfg)
        defaults = (getattr(self.processor, "wemm_defaults", None)
                    or getattr(getattr(self.processor, "video_processor", None), "wemm_defaults", None))
        self.processor_defaults = {"class": type(self.processor).__name__,
                                   "wemm_defaults": dict(defaults) if defaults else None,
                                   "sampling": "per-message"}
        return {"processor_defaults": self.processor_defaults, "video_settings": self.video}

    @contextmanager
    def video_override(self, **changes):
        if not hasattr(self, "video"):
            self.configure_video_processor()
        saved = dict(self.video)
        self.video.update({k: v for k, v in changes.items() if v is not None})
        try:
            yield self.video
        finally:
            self.video = saved

    def _prepare(self, video_path: str, prompt: str):
        if not hasattr(self, "video"):
            self.configure_video_processor()
        keys = self.cfg["model"].get("sampling_keys") or SAMPLING_KEYS
        messages = [{"role": "user", "content": [video_item(video_path, self.video, keys),
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", **(self.cfg["model"].get("chat_template_kwargs") or {}))
        # upstream casts floating inputs (pixel values) to the model dtype
        return inputs.to(device=self.model.device, dtype=self.model.dtype)
