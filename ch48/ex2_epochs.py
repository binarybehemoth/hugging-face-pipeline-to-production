"""Exercise 2: one and six epochs instead of three."""
from ch48.retriever import fit, gold_scores
from lantern import hw

hw.cap_gpu_memory()
for epochs in (1, 6):
    with hw.peak() as p:
        model, trainer = fit(epochs=epochs)
    val = [round(h["eval_val_cosine_mrr@10"], 3)
           for h in trainer.state.log_history
           if "eval_val_cosine_mrr@10" in h]
    g = gold_scores(model)
    print(f"{epochs} epochs, {trainer.state.global_step} steps,"
          f" {p.seconds:.0f} s; validation MRR@10 by epoch {val}")
    print(f"  gold: recall@1 {g['recall@1']:.3f} recall@5"
          f" {g['recall@5']:.3f} MRR@10 {g['mrr@10']:.3f}")
    del model, trainer
    hw.free()
