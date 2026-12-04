"""Run directories, manifests and append-only JSONL outputs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from .config import REPO_ROOT, dump_config

PKGS = ["torch", "transformers", "accelerate", "torchcodec", "qwen-vl-utils",
        "flash-linear-attention", "causal-conv1d", "pycocoevalcap", "numpy"]


def make_run_dir(cfg: dict, run_dir: str | None = None) -> Path:
    if run_dir:
        d = Path(run_dir)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        d = Path(cfg["run"]["output_root"]) / f"{cfg['run']['name']}-{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def write_manifest(run_dir: Path, cfg: dict, extra: dict | None = None,
                   name: str = "manifest.json") -> dict:
    versions = {}
    for p in PKGS:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = {
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "total_mb": torch.cuda.get_device_properties(0).total_memory / 2**20,
                "cuda": torch.version.cuda,
                "bf16": torch.cuda.is_bf16_supported(),
            }
    except Exception:
        pass
    man = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "versions": versions,
        "gpu": gpu,
        **(extra or {}),
    }
    dump_config(cfg, run_dir / "config.resolved.yaml")
    with open(run_dir / name, "w") as f:
        json.dump(man, f, indent=2, default=str)
    return man


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def done_ids(self, key: str = "video_id") -> set[str]:
        if not self.path.exists():
            return set()
        ids = set()
        for rec in read_jsonl(self.path):
            if key in rec and not rec.get("error"):  # failed videos are retried on resume
                ids.add(rec[key])
        return ids

    def write(self, rec: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # tolerate a truncated last line after a crash
    return out
