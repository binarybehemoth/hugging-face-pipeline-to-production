import subprocess

from ch56.server import local_server

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SCRIPT = "../js/ch58/s10_client.mjs"
with local_server(MODEL, 21582, device="cpu",
                  dtype="float32") as base:
    run = subprocess.run(["node", SCRIPT, base, MODEL],
                         capture_output=True, encoding="utf-8")
print(run.stdout + run.stderr, end="")
