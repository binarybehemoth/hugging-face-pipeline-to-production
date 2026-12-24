"""Which device, how much memory, how long: the measuring helpers.

    from lantern import hw
    dev = hw.device()                 # "cuda", "mps" or "cpu"
    print(hw.describe())              # one line about the hardware
    with hw.peak() as p:
        out = model.generate(**inputs, max_new_tokens=40)
    print(p)                          # peak GPU 412 MB, RAM +1,104 MB, 3.2 s

torch and psutil are imported inside the functions, so importing
this module is free. LANTERN_DEVICE in the environment overrides
device(), for example LANTERN_DEVICE=cpu.
"""

from __future__ import annotations

import gc
import os
import random
import threading
import time
from typing import Any


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        return None
    return torch


def _cuda() -> bool:
    torch = _torch()
    return bool(torch is not None and torch.cuda.is_available())


def device() -> str:
    """The best available device: "cuda", "mps" or "cpu".

    The environment variable LANTERN_DEVICE overrides the choice.
    """
    env = os.environ.get("LANTERN_DEVICE", "").strip()
    if env:
        return env
    torch = _torch()
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def describe() -> str:
    """One line about the hardware, for example "NVIDIA GeForce GTX
    1650, 4.0 GB, CUDA 13.2, torch 2.16.0" or "CPU: 4 cores, 32 GB
    RAM, torch 2.16.0". Never a user or machine name."""
    torch = _torch()
    tv = f"torch {torch.__version__.split('+')[0]}" if torch else "no torch"
    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gb = props.total_memory / 2**30
        return f"{props.name}, {gb:.1f} GB, CUDA {torch.version.cuda}, {tv}"
    try:
        import psutil
        cores = psutil.cpu_count(logical=False) or os.cpu_count()
        ram = f", {round(psutil.virtual_memory().total / 2**30)} GB RAM"
    except ImportError:
        cores, ram = os.cpu_count(), ""
    kind = "Apple MPS" if device() == "mps" else "CPU"
    return f"{kind}: {cores} cores{ram}, {tv}"


def gpu_free_mb() -> float | None:
    """Free GPU memory in MB (torch.cuda.mem_get_info), or None."""
    if not _cuda():
        return None
    free, _ = _torch().cuda.mem_get_info()
    return free / 2**20


def cap_gpu_memory(margin_mb: float = 150) -> float | None:
    """Make PyTorch raise OutOfMemoryError instead of spilling.

    On Windows the NVIDIA driver lets a program use more GPU memory
    than the card has by borrowing system memory; the run then goes on
    5 to 30 times slower instead of failing. Call this before the first
    allocation: it limits this process to the memory free now minus
    margin_mb. Returns the cap in MB (None without CUDA).
    """
    if not _cuda():
        return None
    torch = _torch()
    free_b, total_b = torch.cuda.mem_get_info()
    cap = max(free_b - margin_mb * 2**20, 0)
    torch.cuda.set_per_process_memory_fraction(cap / total_b)
    return cap / 2**20


def free() -> float | None:
    """Collect garbage, empty the CUDA cache and reset the peak
    counters; returns the free GPU MB (None without CUDA)."""
    gc.collect()
    if _cuda():
        torch = _torch()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return gpu_free_mb()


def _rss() -> int:
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except ImportError:
        return 0


class peak:  # noqa: N801  (used like a function: with hw.peak() as p)
    """Context manager: what the block needed in memory and time.

    After the block: p.gpu_mb (peak of torch.cuda.max_memory_allocated,
    reset on entry; 0.0 without CUDA), p.gpu_reserved_mb, p.ram_mb (the
    growth of the process's resident memory, sampled every 50 ms by a
    thread) and p.seconds. str(p) is "peak GPU 412 MB, RAM +1,104 MB,
    3.2 s" ("peak RAM +1,104 MB, 3.2 s" without CUDA).
    """

    def __init__(self, device: Any = None) -> None:
        self.device = device
        self.gpu_mb = 0.0
        self.gpu_reserved_mb = 0.0
        self.ram_mb = 0.0
        self.seconds = 0.0
        self._gpu = False

    def __enter__(self) -> "peak":
        dev = str(self.device) if self.device is not None else None
        self._gpu = _cuda() and (dev is None or dev.startswith("cuda"))
        if self._gpu:
            torch = _torch()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._start = self._top = _rss()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(0.05):
            self._top = max(self._top, _rss())

    def __exit__(self, *exc: Any) -> None:
        if self._gpu:
            torch = _torch()
            torch.cuda.synchronize(self.device)
            self.gpu_mb = torch.cuda.max_memory_allocated(self.device) / 2**20
            self.gpu_reserved_mb = (
                torch.cuda.max_memory_reserved(self.device) / 2**20)
        self.seconds = time.perf_counter() - self._t0
        self._stop.set()
        self._thread.join()
        self._top = max(self._top, _rss())
        self.ram_mb = max(0.0, (self._top - self._start) / 2**20)

    def __str__(self) -> str:
        ram = f"RAM +{self.ram_mb:,.0f} MB, {self.seconds:.1f} s"
        if self._gpu:
            return f"peak GPU {self.gpu_mb:,.0f} MB, {ram}"
        return f"peak {ram}"

    __repr__ = __str__


class Timer:
    """Context manager: with Timer() as t: ... then t.seconds."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._t0

    def __str__(self) -> str:
        return f"{self.seconds:.2f} s"

    __repr__ = __str__


def rate(n: float, seconds: float) -> float:
    """n per second (inf when seconds is 0)."""
    return float(n) / seconds if seconds > 0 else float("inf")


def count(model: Any) -> dict[str, Any]:
    """Parameters of a torch.nn.Module: {"params": int, "trainable":
    int, "bytes": int, "dtype": str}; dtype is the one that holds most
    parameters (shared weights are counted once)."""
    params = trainable = nbytes = 0
    by_dtype: dict[str, int] = {}
    for p in model.parameters():
        n = p.numel()
        params += n
        nbytes += n * p.element_size()
        if p.requires_grad:
            trainable += n
        key = str(p.dtype).replace("torch.", "")
        by_dtype[key] = by_dtype.get(key, 0) + n
    dtype = max(by_dtype, key=by_dtype.get) if by_dtype else "none"
    return {"params": params, "trainable": trainable, "bytes": nbytes,
            "dtype": dtype}


def seed(n: int = 0) -> int:
    """Seed Python, NumPy and torch (CPU and CUDA); returns n."""
    random.seed(n)
    try:
        import numpy as np
        np.random.seed(n)
    except ImportError:
        pass
    torch = _torch()
    if torch is not None:
        torch.manual_seed(n)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(n)
    return n
