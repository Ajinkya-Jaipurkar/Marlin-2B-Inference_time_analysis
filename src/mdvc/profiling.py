"""Wall time + GPU memory for one model call.

peak_alloc_mb / peak_reserved_mb come from the PyTorch caching allocator and
cover this process only. nvml_used_mb is device-wide (what nvidia-smi shows,
including the CUDA context and other processes) sampled once at the end, so it
under-reports transient peaks. Report peak_reserved_mb as "VRAM" in the paper
and say so.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

from .types import Profile

_nvml_handle = None


def _nvml_used_mb() -> float | None:
    global _nvml_handle
    try:
        import pynvml  # provided by nvidia-ml-py

        if _nvml_handle is None:
            pynvml.nvmlInit()
            _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(_nvml_handle).used / 2**20
    except Exception:
        return None


@contextmanager
def profiled():
    """Usage: `with profiled() as prof: ...; prof.extra[...] = ...`."""
    prof = Profile()
    torch = None
    try:
        import torch as _t

        if _t.cuda.is_available():
            torch = _t
    except ImportError:
        pass
    if torch is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield prof
    finally:
        if torch is not None:
            torch.cuda.synchronize()
            prof.peak_alloc_mb = torch.cuda.max_memory_allocated() / 2**20
            prof.peak_reserved_mb = torch.cuda.max_memory_reserved() / 2**20
            prof.nvml_used_mb = _nvml_used_mb()
        prof.wall_s = time.perf_counter() - t0
