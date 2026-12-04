"""YAML config with `extends:` inheritance and dotted CLI overrides.

One codebase, several profiles (configs/local.yaml, configs/kaggle.yaml). A run
always writes its fully resolved config next to its outputs.

IMPORTANT: Marlin's remote code and qwen-vl-utils read the video env vars
(FPS, FPS_MAX_FRAMES, VIDEO_MAX_PIXELS, ...) at *import* time. Call
`apply_video_env(cfg)` before anything imports transformers / qwen_vl_utils.
Changing the frame budget therefore needs a new process, not a new call.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    parent = data.pop("extends", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        data = _deep_merge(_load_yaml(parent_path), data)
    return data


def _parse_scalar(text: str) -> Any:
    # yaml gives us ints, floats, bools, null and lists for free.
    return yaml.safe_load(text)


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load a profile and apply `a.b.c=value` overrides."""
    cfg = _load_yaml(Path(path).resolve())
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must be key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        set_dotted(cfg, k.strip(), _parse_scalar(v))
    # Expand ~ and env vars in path-like entries.
    for key in ("data.annotations", "data.video_dir", "data.ids_file", "run.output_root",
                "model.cache_dir", "data.durations_file"):
        val = get_dotted(cfg, key)
        if isinstance(val, str):
            set_dotted(cfg, key, os.path.expandvars(os.path.expanduser(val)))
    return cfg


VIDEO_ENV_KEYS = {
    "reader": "FORCE_QWENVL_VIDEO_READER",
    "max_pixels": "VIDEO_MAX_PIXELS",
    "fps": "FPS",
    "max_frames": "FPS_MAX_FRAMES",
    "min_frames": "FPS_MIN_FRAMES",
}


def apply_video_env(cfg: dict) -> dict[str, str]:
    """Export video sampling settings as env vars. Overwrites existing values.

    Must run before `import transformers` / `import qwen_vl_utils`.
    """
    import sys

    loaded = [m for m in ("transformers", "qwen_vl_utils") if m in sys.modules]
    if loaded:
        raise RuntimeError(
            f"{loaded} already imported; video env vars would be ignored. "
            "Call apply_video_env() first.")
    video = cfg.get("video", {})
    applied = {}
    for key, env in VIDEO_ENV_KEYS.items():
        if video.get(key) is not None:
            os.environ[env] = str(video[key])
            applied[env] = os.environ[env]
    return applied


def dump_config(cfg: dict, path: str | os.PathLike) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
