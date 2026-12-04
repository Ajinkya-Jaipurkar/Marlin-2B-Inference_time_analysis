"""Generic Qwen-VL-style video LM: chat template -> qwen-vl-utils -> generate.

Used for the Qwen3.5-2B control, and for Marlin when model.use_native=false
(handy to check the generic path reproduces Marlin's native outputs).

UNTESTED against real weights from the scaffold environment (no GPU there).
The qwen-vl-utils call follows the Qwen3-VL README pattern for >=0.0.14
(return_video_metadata, image_patch_size=16); if your version differs, fix
_prepare() and keep everything else.
"""

from __future__ import annotations

import inspect

from ..parsing import parse_caption, parse_find, strip_thinking
from ..profiling import profiled
from ..types import CaptionOutput, FindOutput


def resolve_dtype(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return getattr(torch, name)


def has_accelerate() -> bool:
    import importlib.util

    return importlib.util.find_spec("accelerate") is not None


def placement_kwargs(m: dict) -> dict:
    """device_map needs accelerate; without it, load on CPU and .to(device) after.
    use_kernels=True pulls prebuilt kernels (e.g. causal_conv1d) from the HF
    kernels hub via the `kernels` package instead of compiling them."""
    kw = {}
    if has_accelerate():
        kw["device_map"] = {"": m.get("device", "cuda")}
    if m.get("use_kernels"):
        kw["use_kernels"] = True
    return kw


class HFVideoLM:
    auto_class = "AutoModelForImageTextToText"

    def __init__(self, cfg: dict):
        import transformers

        self.cfg = cfg
        m = cfg["model"]
        self.dtype = resolve_dtype(m.get("dtype", "auto"))
        common = dict(revision=m.get("revision"), cache_dir=m.get("cache_dir"))
        self.processor = transformers.AutoProcessor.from_pretrained(
            m["hf_id"], trust_remote_code=True, **common)
        cls = getattr(transformers, self.auto_class)
        self.model = cls.from_pretrained(
            m["hf_id"], trust_remote_code=True, dtype=self.dtype,
            attn_implementation=m.get("attn_implementation", "sdpa"),
            **placement_kwargs(m), **common).eval()
        if not has_accelerate():
            self.model.to(m.get("device", "cuda"))
        if m.get("compile"):
            self.model = self.model.compile() if hasattr(self.model, "compile") else self.model
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

    # ------------------------------------------------------------------ helpers
    def _video_entry(self, video_path: str) -> dict:
        v = self.cfg["video"]
        return {"type": "video", "video": str(video_path), "fps": v["fps"],
                "max_frames": v["max_frames"], "min_frames": v["min_frames"],
                "max_pixels": v["max_pixels"]}

    def _prepare(self, video_path: str, prompt: str):
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [self._video_entry(video_path),
                                                 {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)  # ignored by templates without the switch
        sig = inspect.signature(process_vision_info).parameters
        kw = {}
        if "return_video_kwargs" in sig:
            kw["return_video_kwargs"] = True
        if "return_video_metadata" in sig:
            kw["return_video_metadata"] = True
        if "image_patch_size" in sig:
            kw["image_patch_size"] = 16
        out = process_vision_info(messages, **kw)
        images, videos = out[0], out[1]
        video_kwargs = out[2] if len(out) > 2 else {}
        proc_kw = dict(text=[text], images=images, return_tensors="pt", **(video_kwargs or {}))
        if videos and isinstance(videos[0], tuple):
            vids, metas = zip(*videos)
            proc_kw.update(videos=list(vids), video_metadata=list(metas), do_resize=False)
        else:
            proc_kw.update(videos=videos)
        inputs = self.processor(**proc_kw).to(self.model.device)
        return inputs

    def generate(self, video_path: str, prompt: str, max_new_tokens: int,
                 do_sample: bool = False):
        import torch

        with profiled() as prof:
            inputs = self._prepare(video_path, prompt)
            n_in = int(inputs["input_ids"].shape[1])
            thw = inputs.get("video_grid_thw")
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                          do_sample=do_sample)
            gen = out[0, n_in:]
            raw = self.tokenizer.decode(gen, skip_special_tokens=True)
        prof.extra.update(n_input_tokens=n_in, n_output_tokens=int(gen.shape[0]),
                          video_grid_thw=thw.tolist() if thw is not None else None)
        return raw, int(gen.shape[0]), prof

    # ---------------------------------------------------------------- interface
    def caption(self, video_path: str) -> CaptionOutput:
        m = self.cfg["model"]
        mx = m["caption"]["max_new_tokens"]
        raw, n_out, prof = self.generate(video_path, m["caption_prompt"], mx,
                                         m["caption"].get("do_sample", False))
        raw = strip_thinking(raw)
        scene, events, dropped, n_lines = parse_caption(raw)
        return CaptionOutput(raw=raw, scene=scene, events=events, n_lines=n_lines,
                             n_dropped=len(dropped), dropped_lines=dropped,
                             hit_token_limit=n_out >= mx, n_output_tokens=n_out,
                             profile=prof)

    def find(self, video_path: str, event: str) -> FindOutput:
        m = self.cfg["model"]
        prompt = m["find_prompt"].format(event=event)
        raw, _, prof = self.generate(video_path, prompt, m["find"]["max_new_tokens"])
        raw = strip_thinking(raw)
        span, ok = parse_find(raw)
        return FindOutput(raw=raw, span=span, format_ok=ok, profile=prof)
