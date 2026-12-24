"""Chapter 56: run `transformers serve` for the length of a block.

local_server(model_id=None, port=21560, *, device="auto",
             dtype="auto", extra_args=(), timeout=240,
             log_file=None) -> context manager yielding the base URL
"""
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import httpx


@contextmanager
def local_server(
        model_id: str | None = None, port: int = 21560, *,
        device: str = "auto", dtype: str = "auto",
        extra_args: Sequence[str] = (), timeout: float = 240,
        log_file: str | Path | None = None) -> Iterator[str]:
    """Start `transformers serve` on 127.0.0.1; yield its URL."""
    cmd = [sys.executable, "-m", "transformers.cli.transformers",
           "serve", *([str(model_id)] if model_id else []),
           "--host", "127.0.0.1", "--port", str(port),
           "--device", device, "--dtype", dtype, *extra_args]
    # a pipe that nobody reads would fill up and block the server
    log = open(log_file, "wb") if log_file else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=log,
                            stderr=subprocess.STDOUT)
    base, start = f"http://127.0.0.1:{port}", time.perf_counter()
    try:
        while True:
            if (code := proc.poll()) is not None:
                raise RuntimeError("transformers serve exited"
                                   f" with code {code}")
            try:
                if httpx.get(base + "/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass                     # not listening yet
            if time.perf_counter() - start > timeout:
                raise TimeoutError(f"no answer after {timeout} s")
            time.sleep(0.5)
        yield base
    finally:
        proc.terminate()                 # always stop it
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log_file:
            log.close()
