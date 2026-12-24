"""Chapter 57: llama.cpp's server for the length of a block.

llama_server(gguf_path, port=21570, gpu_layers=99, *, alias="lantern",
             ctx_size=4096, args=(), timeout=180, log_file=None)
    -> context manager yielding "http://127.0.0.1:<port>"
"""
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager

import httpx


@contextmanager
def llama_server(gguf_path, port=21570, gpu_layers=99, *,
                 alias="lantern", ctx_size=4096, args=(),
                 timeout=180, log_file=None) -> Iterator[str]:
    """Run `llama serve` on one GGUF file; yield its base URL."""
    cmd = [shutil.which("llama") or "llama", "serve",
           "-m", str(gguf_path), "--offline",     # no downloads
           "--host", "127.0.0.1", "--port", str(port),
           "-ngl", str(gpu_layers), "-c", str(ctx_size),
           "--alias", alias, *args]   # else the name is the path
    if gpu_layers == 0:
        cmd += ["-dev", "none"]       # CPU only, prompts included
    log = open(log_file, "wb") if log_file else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=log,
                            stderr=subprocess.STDOUT)
    base, start = f"http://127.0.0.1:{port}", time.perf_counter()
    try:
        while True:
            if (code := proc.poll()) is not None:
                raise RuntimeError(f"llama serve exited ({code})")
            try:                      # 503 while loading, then 200
                if httpx.get(base + "/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass                  # not listening yet
            if time.perf_counter() - start > timeout:
                raise TimeoutError(f"no answer after {timeout} s")
            time.sleep(0.25)
        yield base
    finally:
        proc.terminate()              # one process: nothing is left
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log_file:
            log.close()
