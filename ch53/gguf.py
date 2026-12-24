"""Chapter 53: the shop assistant as a GGUF file for llama.cpp.

convert(model_dir, out_file, outtype="bf16", model_name=None)
quantize(src, dst, quant="Q4_K_M") -> Path
ensure_gguf(quant="Q4_K_M") -> Path
served(path, port=21530, ngl=99, args=()) -> context manager
bench(path, ngl=0, n_prompt=256, n_gen=64) -> list[dict]
"""
import sys

if __name__ == "gguf":
    # A script in this folder said "import gguf", and Python found
    # this file first (a script's own folder leads sys.path). Load
    # the gguf package itself and hand it over in place of this.
    import importlib.machinery
    import importlib.util
    import os
    _here = os.path.dirname(os.path.abspath(__file__))
    _path = [p for p in sys.path
             if os.path.abspath(p or os.curdir) != _here]
    _finder = importlib.machinery.PathFinder
    _spec = _finder.find_spec("gguf", _path)
    _real = importlib.util.module_from_spec(_spec)
    sys.modules["gguf"] = _real
    _spec.loader.exec_module(_real)

import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

import lantern

RELEASES = "https://github.com/ggml-org/llama.cpp/releases"
CLONE = ("git clone --depth 1 --branch b13368 --filter=blob:none"
         " --sparse https://github.com/ggml-org/llama.cpp\n"
         "git -C llama.cpp sparse-checkout set"
         " conversion gguf-py")


def llama() -> str:
    """The `llama` command of a llama.cpp build on PATH."""
    exe = shutil.which("llama")
    if exe is None:
        raise FileNotFoundError("no `llama` command on PATH;"
                                " get a build from " + RELEASES)
    return exe


def run(cmd):
    """Run a command; if it fails, raise with its log's end."""
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        log = (r.stdout + r.stderr).decode("utf-8", "replace")
        raise RuntimeError(log.strip()[-400:])
    return r


def convert(model_dir, out_file, outtype="bf16", model_name=None):
    """A Transformers folder -> one GGUF file (the converter)."""
    src = Path(os.environ.get("LLAMA_CPP_DIR",
                              lantern.work("ch53/llama.cpp")))
    script = src / "convert_hf_to_gguf.py"
    if not script.exists():
        raise FileNotFoundError(f"{script} is missing; get it"
                                " with\n" + CLONE)
    cmd = [sys.executable, str(script), str(model_dir),
           "--outfile", str(out_file), "--outtype", outtype]
    if model_name:                     # else the folder's name
        cmd += ["--model-name", model_name]
    run(cmd)
    return Path(out_file)


def quantize(src, dst, quant="Q4_K_M"):
    """A 16-bit GGUF file -> a quantized one (llama quantize)."""
    run([llama(), "quantize", str(src), str(dst), quant])
    return Path(dst)


def ensure_gguf(quant="Q4_K_M") -> Path:
    """Chapter 46's assistant as GGUF; builds it if missing."""
    name = f"lantern-assistant-{quant.lower()}.gguf"
    out = lantern.work("ch53/" + name)
    if out.exists():
        return out
    print(f"building ch53/{name}: about 1 minute on the CPU")
    from ch46.assistant import ensure_assistant
    bf16 = lantern.work("ch53/lantern-assistant-bf16.gguf")
    if not bf16.exists():
        convert(ensure_assistant(), bf16,
                model_name="Lantern Assistant")
    return bf16 if out == bf16 else quantize(bf16, out, quant)


@contextmanager
def served(path, port=21530, ngl=99, args=()):
    """Run `llama serve` on one GGUF file; yield its base URL."""
    cmd = [llama(), "serve", "-m", str(path), "--offline",
           "--host", "127.0.0.1", "--port", str(port),
           "-ngl", str(ngl), *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):               # up to two minutes
            if proc.poll() is not None:
                raise RuntimeError("llama serve exited")
            try:
                if httpx.get(url + "/health").status_code == 200:
                    break                  # 503 while loading
            except httpx.HTTPError:
                pass                       # not listening yet
            time.sleep(0.5)
        else:
            raise TimeoutError("llama serve did not answer")
        yield url
    finally:
        proc.terminate()                   # stop it, always
        proc.wait(15)


def bench(path, ngl=0, n_prompt=256, n_gen=64) -> list[dict]:
    """Prompt and generation speed measured by `llama bench`."""
    cmd = [llama(), "bench", "-m", str(path), "-r", "2",
           "-p", str(n_prompt), "-n", str(n_gen),
           "-ngl", str(ngl), "-o", "json"]
    if ngl == 0:
        cmd += ["-dev", "none"]        # no GPU, even for prompts
    rows = json.loads(run(cmd).stdout)
    return [{"test": f"pp{x['n_prompt']}" if x["n_prompt"]
             else f"tg{x['n_gen']}", "n_prompt": x["n_prompt"],
             "n_gen": x["n_gen"], "tokens_per_s": x["avg_ts"]}
            for x in rows]
