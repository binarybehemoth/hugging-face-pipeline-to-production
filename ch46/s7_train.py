import json

from ch46.assistant import train_assistant
from lantern import hw, show

hw.cap_gpu_memory()                  # raise instead of spilling
with hw.peak() as p:
    merged = train_assistant()       # work/ch46/assistant-merged
adapter = merged.parent / "assistant-adapter"
state = json.loads((adapter / "trainer_state.json").read_text())
logs = state["log_history"]
seconds = logs[-1]["train_runtime"]
print(f"{state['global_step']} optimizer steps, training"
      f" {seconds:.0f} s, in all {p.seconds:.0f} s")
print(f"peak GPU memory {p.gpu_mb:,.0f} MB")
print("training loss every 25 steps:")
print(" ", *(f"{h['loss']:.2f}" for h in logs if "loss" in h))
for h in (h for h in logs if "eval_loss" in h):
    loss, acc = h["eval_loss"], h["eval_mean_token_accuracy"]
    print(f"epoch {h['epoch']:.0f}: eval loss {loss:.3f},"
          f" token accuracy {acc:.3f}")
for f in (adapter / "adapter_model.safetensors",
          merged / "model.safetensors"):
    size = show.size(f.stat().st_size)
    print(f"{f.parent.name}/{f.name}: {size}")
