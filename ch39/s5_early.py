import shutil
from pathlib import Path

from transformers import (EarlyStoppingCallback, PrinterCallback,
                          Trainer)

from common import args, new_model, parts
from lantern import show

trainer = Trainer(
    model=new_model(), **parts,
    args=args("early", epochs=12, learning_rate=1e-4,
              eval_strategy="steps", eval_steps=16,
              save_strategy="steps", save_steps=16,
              save_total_limit=1, load_best_model_at_end=True,
              metric_for_best_model="macro_f1"),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
trainer.remove_callback(PrinterCallback)
trainer.train()
state = trainer.state
print(f"planned {state.max_steps} steps, stopped at"
      f" {state.global_step}; macro-F1 by step:")
evals = [h for h in state.log_history if "eval_macro_f1" in h]
show.say("  ".join(f"{h['step']}:{h['eval_macro_f1']:.3f}"
                   for h in evals))
best = Path(state.best_model_checkpoint)
print(f"best {best.name} ({state.best_metric:.3f});"
      f" greater_is_better={trainer.args.greater_is_better}")
print("on disk:", [p.name for p in best.parent.iterdir()])
print(f"in memory now: {trainer.evaluate()['eval_macro_f1']:.3f}")
shutil.rmtree(best.parent)
