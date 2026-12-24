import shutil
from pathlib import Path

from ch38.router import train_router
from lantern import hw, show

with hw.peak() as p:
    trainer = train_router()
log, state = trainer.state.log_history, trainer.state
print(f"{state.global_step} steps on {trainer.model.device}:"
      f" {p.seconds:.0f} s in all, peak GPU {p.gpu_mb:,.0f} MB")
show.say(str({k: f"{v:.4g}" for k, v in log[0].items()
              if k != "step"}))
show.table([[h["step"]] + [f"{h['eval_' + k]:.3f}" for k in
                           ("loss", "accuracy", "macro_f1")]
            for h in log if "eval_loss" in h],
           headers=["step", "eval_loss", "accuracy", "macro_f1"])
end = log[-1]
print(f"train_runtime {end['train_runtime']:.0f} s,"
      f" train_loss {end['train_loss']:.3f}")
best = Path(state.best_model_checkpoint)
kept = sorted(c.name for c in best.parent.glob("checkpoint-*"))
sizes = {f.name: f.stat().st_size for f in best.iterdir()}
print(f"kept: {', '.join(kept)}; best: {best.name},"
      f" {show.size(sum(sizes.values()))}")
show.say(", ".join(f"{name} {show.size(sizes[name])}" for name
                   in ("model.safetensors", "optimizer.pt")))
for name in kept:
    shutil.rmtree(best.parent / name)
