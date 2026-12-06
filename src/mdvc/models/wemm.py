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


class WeMMVideoLM(HFVideoLM):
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
