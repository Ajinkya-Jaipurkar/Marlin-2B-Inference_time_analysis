"""Marlin-2B wrapper around its native .caption() / .find() (remote code).

Adds: timing + VRAM per call, our own re-parse of the raw text (to count
dropped lines, which Marlin's parser discards silently), output-token count and
a token-limit flag (repetition loops).

UNTESTED against real weights from the scaffold environment (no GPU there).
The native call signatures are taken from the model card:
  caption(video_path, max_new_tokens=2048, prompt=None, do_sample=False, ...)
      -> {"caption", "scene", "events": [{"start","end","description"}]}
  find(video_path, event=...) -> {"raw", "span": (s, e) | None, "format_ok"}
Kwargs are filtered against the real signature, so minor drift is tolerated.
"""

from __future__ import annotations

import inspect

from ..parsing import parse_caption, parse_find, strip_thinking
from ..profiling import profiled
from ..types import CaptionOutput, FindOutput
from .hf_video_lm import HFVideoLM, has_accelerate, placement_kwargs, resolve_dtype


def _call(fn, *args, **kwargs):
    params = inspect.signature(fn).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **kwargs)


class MarlinModel(HFVideoLM):
    auto_class = "AutoModelForCausalLM"

    def __init__(self, cfg: dict):
        self.use_native = cfg["model"].get("use_native", True)
        if not self.use_native:
            super().__init__(cfg)
            return
        import transformers

        self.cfg = cfg
        m = cfg["model"]
        self.dtype = resolve_dtype(m.get("dtype", "auto"))
        common = dict(revision=m.get("revision"), cache_dir=m.get("cache_dir"))
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            m["hf_id"], trust_remote_code=True, dtype=self.dtype,
            attn_implementation=m.get("attn_implementation", "sdpa"),
            **placement_kwargs(m), **common).eval()
        if not has_accelerate():
            self.model.to(m.get("device", "cuda"))
        if m.get("compile") and hasattr(self.model, "compile"):
            self.model.compile()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            m["hf_id"], trust_remote_code=True, **common)

    def _n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def caption(self, video_path: str) -> CaptionOutput:
        if not self.use_native:
            return super().caption(video_path)
        c = self.cfg["model"]["caption"]
        with profiled() as prof:
            res = _call(self.model.caption, str(video_path),
                        max_new_tokens=c["max_new_tokens"], do_sample=c.get("do_sample", False))
        raw = strip_thinking(res.get("caption") or res.get("raw") or "")
        scene, events, dropped, n_lines = parse_caption(raw)
        n_out = self._n_tokens(raw)
        native = {"scene": res.get("scene"), "events": res.get("events")}
        n_native = len(res.get("events") or [])
        if n_native != len(events):
            prof.extra["parser_disagreement"] = {"native": n_native, "ours": len(events)}
        return CaptionOutput(raw=raw, scene=scene, events=events, n_lines=n_lines,
                             n_dropped=len(dropped), dropped_lines=dropped,
                             # re-tokenised count; can be off by a few tokens
                             hit_token_limit=n_out >= c["max_new_tokens"] - 4,
                             n_output_tokens=n_out, profile=prof, native=native)

    def find(self, video_path: str, event: str) -> FindOutput:
        if not self.use_native:
            return super().find(video_path, event)
        with profiled() as prof:
            res = _call(self.model.find, str(video_path), event=event,
                        max_new_tokens=self.cfg["model"]["find"]["max_new_tokens"])
        raw = strip_thinking(res.get("raw") or "")
        span, ok = parse_find(raw)
        native_span = res.get("span")
        if native_span is not None:
            span = (float(native_span[0]), float(native_span[1]))
            ok = bool(res.get("format_ok", ok))
        return FindOutput(raw=raw, span=span, format_ok=ok, profile=prof)
