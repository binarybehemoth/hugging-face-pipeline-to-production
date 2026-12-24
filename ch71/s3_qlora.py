import json

from ch45.qlora import ensure_qlora

folder = ensure_qlora()          # trains only if it is missing
cfg = json.loads((folder / "adapter_config.json").read_text())
print({k: cfg[k] for k in ("r", "lora_alpha", "lora_dropout")})
print("targets:", *sorted(cfg["target_modules"]))
size = (folder / "adapter_model.safetensors").stat().st_size
run = json.loads((folder / "run.json").read_text())
log = json.loads((folder / "trainer_state.json").read_text())
loss = [f"{h['loss']:.2f}" for h in log["log_history"]
        if "loss" in h]
secs, peak = run["seconds"], run["peak_gpu_mb"]
print(f"adapter {size:,} bytes; {log['global_step']} steps in"
      f" {secs:.0f} s, peak {peak:,.0f} MB")
print("loss every 25 steps:", *loss)
