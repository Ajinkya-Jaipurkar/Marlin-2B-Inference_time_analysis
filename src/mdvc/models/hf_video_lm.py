"""Generic Qwen-VL-style video LM: processor.apply_chat_template -> generate.

Used for the Qwen3.5-2B control, and for Marlin when model.use_native=false
(handy to check the generic path reproduces Marlin's native outputs).

Video input goes through processor.apply_chat_template, the same route Marlin's
native caption()/find() take, with the frame/pixel settings from configs
`video:` applied explicitly. Both models therefore see identical frames, and
every call logs the real video_grid_thw.

UNTESTED against real weights from the scaffold environment (no GPU there).
scripts/inspect_marlin.py --fidelity checks this path reproduces native output.
"""

from __future__ import annotations

from contextlib import contextmanager

from ..parsing import parse_caption, parse_find, strip_thinking
from ..profiling import profiled
from ..types import CaptionOutput, FindOutput
from ..video import grid_summary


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


class NaNDetected(RuntimeError):
    """Raised by the NaN guard when the LM head produces non-finite logits
    (fp16 overflow on GPUs without bf16, e.g. Kaggle's T4)."""


def install_nan_guard(module) -> object:
    """Forward hook on the LM head: checks only the last position, so the cost
    is one reduction over the vocabulary per decoding step."""
    import torch

    def hook(_mod, _inp, out):
        logits = out[0] if isinstance(out, tuple) else out
        if not torch.isfinite(logits[..., -1, :]).all():
            raise NaNDetected("non-finite logits from the LM head")

    return module.register_forward_hook(hook)


def attn_candidates(requested: str) -> list[str]:
    """Requested implementation first, then safer fallbacks."""
    order = [requested, "sdpa", "eager"]
    return [a for i, a in enumerate(order) if a and a not in order[:i]]


def gqa_sdpa_policy(setting, capability) -> bool | None:
    """Whether to let transformers call SDPA with enable_gqa (None = leave its default).

    Qwen3.5's full-attention layers use grouped KV heads. With enable_gqa, PyTorch
    only has the flash and math kernels; flash needs sm80+, so on a T4 (sm75) every
    long prompt fell back to the math kernel and materialized the full score matrix
    (a 6.3 GiB allocation per call, OOM on 200/200 VidChapters videos). Without it,
    transformers repeats K/V (small) and SDPA can use the memory-efficient kernel."""
    if setting in (True, "on", "true"):
        return True
    if setting in (False, "off", "false"):
        return False
    if capability is None:
        return None
    return False if tuple(capability) < (8, 0) else None


def apply_gqa_sdpa_policy(setting) -> dict:
    note = {"sdpa_gqa": setting}
    try:
        import torch

        cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    except Exception:
        cap = None
    policy = gqa_sdpa_policy(setting, cap)
    note.update(capability=cap, policy="default" if policy is None else ("forced_on" if policy else "off"))
    if policy is not None:
        try:
            import transformers.integrations.sdpa_attention as sa

            if not hasattr(sa, "_mdvc_orig_use_gqa"):
                sa._mdvc_orig_use_gqa = sa.use_gqa_in_sdpa
            sa.use_gqa_in_sdpa = (lambda *a, **k: True) if policy else (lambda *a, **k: False)
        except (ImportError, AttributeError) as e:
            note["error"] = f"{type(e).__name__}: {e}"
    if cap is not None and tuple(cap) < (8, 0):
        note["mem_efficient_probe"] = probe_mem_efficient()
    return note


def probe_mem_efficient(head_dim: int = 256) -> str:
    """Can SDPA's memory-efficient kernel run a causal fp16 call at this head dim?"""
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q = torch.randn(1, 2, 64, head_dim, device="cuda", dtype=torch.float16)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        return "ok"
    except Exception as e:  # report, do not fail the load
        return f"unavailable: {type(e).__name__}: {str(e)[:200]}"


class HFVideoLM:
    auto_class = "AutoModelForImageTextToText"

    def __init__(self, cfg: dict):
        import transformers

        self.cfg = cfg
        m = cfg["model"]
        common = dict(revision=m.get("revision"), cache_dir=m.get("cache_dir"))
        self.processor = transformers.AutoProcessor.from_pretrained(
            m["hf_id"], trust_remote_code=True, **common)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.load_weights(m.get("dtype", "auto"))
        self.configure_video_processor()

    def load_weights(self, dtype: str) -> None:
        """(Re)load weights; used again by the fp32 fallback after a NaN."""
        import transformers

        m = self.cfg["model"]
        common = dict(revision=m.get("revision"), cache_dir=m.get("cache_dir"))
        if getattr(self, "model", None) is not None:
            del self.model
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        self.dtype = resolve_dtype(dtype)
        cls = getattr(transformers, self.auto_class)
        errors = {}
        for attn in attn_candidates(m.get("attn_implementation", "sdpa")):
            try:
                self.model = cls.from_pretrained(
                    m["hf_id"], trust_remote_code=True, dtype=self.dtype,
                    attn_implementation=attn, **placement_kwargs(m), **common).eval()
                self.attn_implementation = attn
                break
            except (ValueError, ImportError) as e:  # attention backend unavailable here
                errors[attn] = f"{type(e).__name__}: {e}"
        else:
            raise RuntimeError(f"could not load with any attention implementation: {errors}")
        self.load_notes = {"dtype": str(self.dtype), "attn_implementation": self.attn_implementation,
                           "attn_fallback_errors": errors,
                           "sdpa": apply_gqa_sdpa_policy(m.get("sdpa_gqa", "auto"))}
        print(f"[model] {self.load_notes['sdpa']}")
        if errors:
            print(f"[model] attention fallback -> {self.attn_implementation}: {errors}")
        if not has_accelerate():
            self.model.to(m.get("device", "cuda"))
        if m.get("compile") and hasattr(self.model, "compile"):
            self.model.compile()
        if m.get("nan_guard", False):
            head = self.model.get_output_embeddings()
            self._nan_hook = install_nan_guard(head) if head is not None else None

    @contextmanager
    def video_override(self, **changes):
        """Temporarily change video settings (e.g. total_pixels for find calls)."""
        if not hasattr(self, "video"):
            self.configure_video_processor()
        saved = dict(self.video)
        self.video.update({k: v for k, v in changes.items() if v is not None})
        vp = self.processor.video_processor
        vp.min_frames, vp.max_frames = self.video["min_frames"], self.video["max_frames"]
        try:
            yield self.video
        finally:
            self.video = saved
            vp.min_frames, vp.max_frames = saved["min_frames"], saved["max_frames"]

    # ------------------------------------------------------------------ helpers
    def configure_video_processor(self) -> dict:
        """Apply configs `video:` to this processor and return what it now uses.

        min/max_frames are read from the processor's attributes inside
        sample_frames, so they are set as attributes. fps, size and
        cap_pixels_per_frame go in as call-time kwargs (see _video_kwargs).
        """
        from ..video import video_settings

        self.video = video_settings(self.cfg)
        vp = self.processor.video_processor
        self.processor_defaults = {
            "class": type(vp).__name__, "fps": getattr(vp, "fps", None),
            "min_frames": getattr(vp, "min_frames", None), "max_frames": getattr(vp, "max_frames", None),
            "size": dict(vp.size) if getattr(vp, "size", None) is not None else None,
            "cap_pixels_per_frame": getattr(vp, "cap_pixels_per_frame", None),
            "patch_size": getattr(vp, "patch_size", None), "merge_size": getattr(vp, "merge_size", None),
        }
        if self.video["min_pixels"] is None:
            self.video["min_pixels"] = int((self.processor_defaults["size"] or {}).get("shortest_edge", 131072))
        vp.min_frames = self.video["min_frames"]
        vp.max_frames = self.video["max_frames"]
        return {"processor_defaults": self.processor_defaults, "video_settings": self.video}

    def _video_kwargs(self) -> dict:
        v = self.video
        return {"fps": v["fps"], "do_sample_frames": True,
                "size": {"longest_edge": v["total_pixels"], "shortest_edge": v["min_pixels"]},
                "cap_pixels_per_frame": v["cap_pixels_per_frame"]}

    def _prepare(self, video_path: str, prompt: str):
        """Same path Marlin's native caption()/find() use: apply_chat_template with
        the video loaded and sampled by transformers (no qwen-vl-utils)."""
        if not hasattr(self, "video"):
            self.configure_video_processor()
        messages = [{"role": "user", "content": [{"type": "video", "video": str(video_path)},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"videos_kwargs": self._video_kwargs()},
            **(self.cfg["model"].get("chat_template_kwargs") or {}))
        return inputs.to(self.model.device)

    def generate(self, video_path: str, prompt: str, max_new_tokens: int,
                 do_sample: bool = False, stopping=None):
        import torch

        with profiled() as prof:
            inputs = self._prepare(video_path, prompt)
            n_in = int(inputs["input_ids"].shape[1])
            thw = inputs.get("video_grid_thw")
            gen_kw = dict(self.cfg["model"].get("generation_kwargs") or {})
            if stopping is not None:
                gen_kw["stopping_criteria"] = stopping(n_in)
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                          do_sample=do_sample, **gen_kw)
            gen = out[0, n_in:]
            raw = self.tokenizer.decode(gen, skip_special_tokens=True)
        prof.extra.update(n_input_tokens=n_in, n_output_tokens=int(gen.shape[0]),
                          video_input=grid_summary(thw.tolist()[0] if thw is not None else None))
        return raw, int(gen.shape[0]), prof

    # ---------------------------------------------------------------- interface
    def caption(self, video_path: str) -> CaptionOutput:
        m = self.cfg["model"]
        mx = m["caption"]["max_new_tokens"]
        stopping = None
        if m.get("loop_stop"):
            from .loop_stop import make_loop_stop

            stopping = make_loop_stop(self.tokenizer, self.cfg)
        raw, n_out, prof = self.generate(video_path, m["caption_prompt"], mx,
                                         m["caption"].get("do_sample", False), stopping=stopping)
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
