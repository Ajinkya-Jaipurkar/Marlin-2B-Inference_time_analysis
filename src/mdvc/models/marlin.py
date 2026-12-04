"""Marlin-2B.

Default (model.use_native: false): the shared HFVideoLM path, so Marlin and the
Qwen3.5-2B control get byte-identical video inputs from configs `video:`, and
every call logs the real video_grid_thw.

model.use_native: true calls Marlin's own .caption()/.find(). Those build
inputs with the processor's built-in defaults and ignore configs `video:`, so
native mode refuses to run unless the video settings equal those defaults.
Use it for the fidelity check (scripts/inspect_marlin.py --fidelity), which
should show native and shared-path outputs are identical under greedy decoding.

Native signatures (model card):
  caption(video_path, max_new_tokens=2048, prompt=None, do_sample=False, ...)
      -> {"caption", "scene", "events": [{"start","end","description"}]}
  find(video_path, event=...) -> {"raw", "span": (s, e) | None, "format_ok"}
"""

from __future__ import annotations

import inspect

from ..parsing import parse_caption, parse_find, strip_thinking
from ..profiling import profiled
from ..types import CaptionOutput, FindOutput
from .hf_video_lm import HFVideoLM


def _call(fn, *args, **kwargs):
    params = inspect.signature(fn).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **kwargs)


class MarlinModel(HFVideoLM):
    auto_class = "AutoModelForCausalLM"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.use_native = cfg["model"].get("use_native", False)
        if self.use_native:
            self._check_native_matches_config()

    def _check_native_matches_config(self) -> None:
        d, v = self.processor_defaults, self.video
        mism = {k: (d.get(k), v[k]) for k in ("fps", "max_frames", "min_frames")
                if d.get(k) is not None and float(d[k]) != float(v[k])}
        if d.get("size") and int(d["size"].get("longest_edge", -1)) != v["total_pixels"]:
            mism["total_pixels"] = (d["size"].get("longest_edge"), v["total_pixels"])
        if bool(d.get("cap_pixels_per_frame")) != v["cap_pixels_per_frame"]:
            mism["cap_pixels_per_frame"] = (d.get("cap_pixels_per_frame"), v["cap_pixels_per_frame"])
        if mism:
            raise ValueError(
                "model.use_native=true ignores configs `video:`, but these differ from Marlin's "
                f"processor defaults (default, config): {mism}. Use the shared path instead.")

    def _n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    # ---------------------------------------------------------------- native
    def native_caption(self, video_path: str) -> CaptionOutput:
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
        prof.extra["native"] = True
        return CaptionOutput(raw=raw, scene=scene, events=events, n_lines=n_lines,
                             n_dropped=len(dropped), dropped_lines=dropped,
                             # re-tokenised count of the decoded text; measured 2041
                             # for a generation that hit the 2048 cap, so allow slack
                             hit_token_limit=n_out >= c["max_new_tokens"] - 16,
                             n_output_tokens=n_out, profile=prof, native=native)

    def native_find(self, video_path: str, event: str) -> FindOutput:
        with profiled() as prof:
            res = _call(self.model.find, str(video_path), event=event,
                        max_new_tokens=self.cfg["model"]["find"]["max_new_tokens"])
        raw = strip_thinking(res.get("raw") or "")
        span, ok = parse_find(raw)
        native_span = res.get("span")
        if native_span is not None:
            span = (float(native_span[0]), float(native_span[1]))
            ok = bool(res.get("format_ok", ok))
        prof.extra["native"] = True
        return FindOutput(raw=raw, span=span, format_ok=ok, profile=prof)

    # ------------------------------------------------------------- interface
    def caption(self, video_path: str) -> CaptionOutput:
        return self.native_caption(video_path) if self.use_native else super().caption(video_path)

    def find(self, video_path: str, event: str) -> FindOutput:
        return self.native_find(video_path, event) if self.use_native else super().find(video_path, event)
