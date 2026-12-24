"""Try the next Transformers minor version in a fresh environment.

usage: python ex4_upgrade_check.py 5.28.0 [--here]
  builds work/ch68/try-<version> with uv, installs the book's pins
  with transformers replaced by <version>, runs s3_smoke.py there and
  exits with code 1 if any line of its output contains FAIL.
  --here skips the new environment and runs the smoke test with the
  current interpreter (to test this script itself).
"""
import os
import subprocess
import sys
from pathlib import Path

import lantern

HERE = Path(__file__).parent
PINS = HERE.parent / "ch03" / "requirements.txt"


def build_env(version):
    env_dir = lantern.work(f"ch68/try-{version}")
    pins = [f"transformers=={version}" if line.startswith(
        "transformers==") else line
        for line in PINS.read_text().splitlines()]
    req = env_dir / "requirements.txt"
    req.write_text("\n".join(pins) + "\n")
    subprocess.run(["uv", "venv", str(env_dir / ".venv")], check=True)
    py = env_dir / ".venv" / ("Scripts" if os.name == "nt"
                              else "bin") / "python"
    subprocess.run(["uv", "pip", "install", "--python", str(py),
                    "-r", str(req)], check=True)
    return str(py)


def main():
    version = sys.argv[1]
    py = sys.executable if "--here" in sys.argv else build_env(version)
    run = subprocess.run([py, str(HERE / "s3_smoke.py")],
                         capture_output=True, text=True)
    print(run.stdout, end="")
    failed = run.returncode != 0 or "FAIL" in run.stdout
    print("smoke test:", "FAILED" if failed else "passed",
          f"(transformers {version})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
