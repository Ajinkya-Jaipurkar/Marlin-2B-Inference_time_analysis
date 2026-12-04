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
  * frames actually sampled, video_grid_thw, visual/text token counts
  * the timestamp text the processor inserts (first/last few), to confirm
    format and that it reaches the video's end
  * with --determinism: two greedy caption() calls, byte-identical or not
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdvc.config import apply_video_env, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--video", required=True)
    ap.add_argument("--determinism", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    print("video env:", apply_video_env(cfg))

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

    # Frame sampling + timestamp tokens through the generic processor path.
    from mdvc.models.hf_video_lm import HFVideoLM

    if not hasattr(m, "processor"):
        m.processor = transformers.AutoProcessor.from_pretrained(
            cfg["model"]["hf_id"], trust_remote_code=True, revision=cfg["model"].get("revision"))
    inputs = HFVideoLM._prepare(m, args.video, cfg["model"]["caption_prompt"])
    ids = inputs["input_ids"][0]
    thw = inputs.get("video_grid_thw")
    print("\nvideo_grid_thw:", thw.tolist() if thw is not None else None,
          "(T = temporal groups; frames = 2*T)")
    print("input tokens:", int(ids.shape[0]))
    text = m.processor.tokenizer.decode(ids, skip_special_tokens=False)
    stamps = re.findall(r"<[\d.]+ seconds>", text)
    print(f"timestamp tokens: {len(stamps)}; first {stamps[:3]} last {stamps[-3:]}")
    if not stamps:
        print("  none matched '<x seconds>'; inspect this excerpt:")
        print("  ", re.sub(r"(<\|video_pad\|>)+", "<video_pad*N>", text)[:1500])

    if args.determinism:
        a = m.caption(args.video)
        b = m.caption(args.video)
        print("\n[determinism] identical:", a.raw == b.raw,
              f"| events {len(a.events)} | dropped {a.n_dropped} | tokens {a.n_output_tokens}",
              f"| {a.profile.wall_s:.1f}s | peak reserved {a.profile.peak_reserved_mb} MB")
        print(a.raw[:2000])


if __name__ == "__main__":
    main()
