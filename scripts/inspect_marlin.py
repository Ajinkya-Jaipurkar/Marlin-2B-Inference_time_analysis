"""Environment + model verification (tests T1-T4 of the reproduction plan).

Run once per machine before any experiment and keep the printed output with
your notes. It does NOT generate captions unless --determinism is given.

  python scripts/inspect_marlin.py --config configs/local.yaml --video path/to/clip.mp4
  python scripts/inspect_marlin.py --config configs/local.yaml --video long.mp4 --determinism

Prints:
  * fast-path kernels: whether flash-linear-attention / causal-conv1d import
    (without them transformers silently uses slow torch ops for Gated DeltaNet)
  * prompt strings found in Marlin's remote modeling code (paste the exact
    find prompt into configs/base.yaml: model.find_prompt)
  * the video processor's defaults vs the settings we apply, the real
    video_grid_thw (frames, frame size, visual tokens) and mdvc's prediction
  * the timestamp text the processor inserts (first/last few), to confirm
    format and that it reaches the video's end
  * with --determinism: two greedy caption() calls, byte-identical or not
  * with --fidelity: Marlin's native caption() vs our shared input path; must
    be identical before Marlin and Qwen numbers are comparable
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--video", required=True)
    ap.add_argument("--determinism", action="store_true")
    ap.add_argument("--fidelity", action="store_true",
                    help="compare Marlin's native caption() with the shared input path (needs default video settings)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    notes = {
        "accelerate": "REQUIRED for device_map (we fall back to .to(device) without it)",
        "fla": "IMPORTANT: Gated DeltaNet delta-rule kernels; without it the slow torch path runs",
        "causal_conv1d": "optional: short conv; torch fallback is cheap",
        "flash_attn": "not used (we run attn_implementation=sdpa)",
    }
    for mod, note in notes.items():
        try:
            importlib.import_module(mod)
            print(f"[deps] {mod}: OK")
        except Exception as e:
            print(f"[deps] {mod}: MISSING ({type(e).__name__}) - {note}")

    import torch
    import transformers

    print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
              "bf16:", torch.cuda.is_bf16_supported())

    from mdvc.models import load_model
    from mdvc.video import probe

    print("video:", probe(args.video))
    m = load_model(cfg)
    model = m.model
    mod = sys.modules.get(type(model).__module__)
    if mod is not None:
        src = inspect.getsource(mod)
        print("\n[prompts found in remote code]")
        for s in sorted(set(re.findall(r'"""(.*?)"""|"([^"\n]{40,})"', src, re.S)), key=str):
            txt = (s[0] or s[1]).strip()
            if re.search(r"time|event|clip|video|describe|identify", txt, re.I) and len(txt) < 800:
                print("  ---\n  " + txt.replace("\n", "\n  "))
        for name in dir(mod):
            if "PROMPT" in name.upper():
                print(f"  {name} = {getattr(mod, name)!r}")

    # Video input exactly as the shared path builds it (same for every model).
    import json

    from mdvc.video import grid_summary, predicted_input

    print("\n[video processor defaults]", json.dumps(m.processor_defaults, default=str))
    print("[video settings used]     ", json.dumps(m.video))
    inputs = m._prepare(args.video, cfg["model"]["caption_prompt"])
    ids = inputs["input_ids"][0]
    thw = inputs.get("video_grid_thw")
    real = grid_summary(thw.tolist()[0]) if thw is not None else None
    pred = predicted_input(args.video, cfg)
    print("real input:     ", real)
    print("predicted input:", {k: pred[k] for k in ("grid_thw", "frames", "frame_h", "frame_w", "visual_tokens")}
          if pred else None)
    if real and pred and real["grid_thw"] != pred["grid_thw"]:
        print("  WARNING: predict_grid disagrees with the processor; fix mdvc.video.predict_grid")
    print("input tokens:", int(ids.shape[0]))
    text = m.tokenizer.decode(ids, skip_special_tokens=False)
    stamps = re.findall(r"<[\d.]+ seconds>", text)
    print(f"timestamp tokens: {len(stamps)}; first {stamps[:3]} last {stamps[-3:]}")
    if not stamps:
        print("  none matched '<x seconds>'; inspect this excerpt:")
        print("  ", re.sub(r"(<\|video_pad\|>)+", "<video_pad*N>", text)[:1500])

    # What Marlin's NATIVE .caption()/.find() actually feeds the model: it calls
    # processor.apply_chat_template directly (transformers' video processor,
    # configured by processor_config.json), NOT qwen-vl-utils, so the FPS /
    # FPS_MAX_FRAMES / VIDEO_MAX_PIXELS env vars may not apply to it.
    native_model = getattr(m, "model", None)
    if getattr(m, "use_native", False) and hasattr(native_model, "processor"):
        vp = native_model.processor.video_processor
        print("\n[native path] video_processor:",
              {k: getattr(vp, k, None) for k in ("fps", "max_frames", "min_frames", "size")})
        msgs = [{"role": "user", "content": [{"type": "video", "video": str(args.video)},
                                             {"type": "text", "text": "x"}]}]
        nat = native_model.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        nthw = nat.get("video_grid_thw")
        print("[native path] video_grid_thw:", nthw.tolist() if nthw is not None else None,
              "| input tokens:", int(nat["input_ids"].shape[1]))
        del nat

    if args.determinism:
        a = m.caption(args.video)
        b = m.caption(args.video)
        print("\n[determinism] identical:", a.raw == b.raw,
              f"| events {len(a.events)} | dropped {a.n_dropped} | tokens {a.n_output_tokens}",
              f"| {a.profile.wall_s:.1f}s | peak reserved {a.profile.peak_reserved_mb} MB")
        print("hit_token_limit:", a.hit_token_limit,
              "| last event:", (a.events[-1] if a.events else None))
        if a.profile.extra:
            print("profile extra:", a.profile.extra)
        print(a.raw)
        if a.dropped_lines:
            print("[dropped lines]", a.dropped_lines)
        if a.events:
            ev = a.events[len(a.events) // 2]
            desc = ev.text
            f = m.find(args.video, desc)
            print(f"\n[find] query: {desc!r}\n  caption span: {ev}\n  raw: {f.raw!r}"
                  f"\n  span: {f.span} format_ok: {f.format_ok}"
                  f" | {f.profile.wall_s:.1f}s | peak reserved {f.profile.peak_reserved_mb} MB")

    if args.fidelity:
        if not hasattr(m, "native_caption"):
            sys.exit("--fidelity needs model.name=marlin")
        from mdvc.models.hf_video_lm import HFVideoLM

        m._check_native_matches_config()
        shared = HFVideoLM.caption(m, args.video)
        native = m.native_caption(args.video)
        same = shared.raw == native.raw
        print("\n[fidelity] shared path == native caption():", same,
              f"| shared {shared.profile.wall_s:.1f}s, native {native.profile.wall_s:.1f}s")
        if not same:
            print("--- native ---\n" + native.raw[:1500] + "\n--- shared ---\n" + shared.raw[:1500])
            print("Likely causes: prompt text, message order, chat_template_kwargs, generation args.")


if __name__ == "__main__":
    main()
