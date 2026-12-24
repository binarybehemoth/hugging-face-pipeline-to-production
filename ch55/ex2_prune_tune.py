"""Exercise 2 (answers): prune the router, then fine-tune one epoch
with the masks in place, so that the zeros stay zeros."""
import torch
import torch.nn.utils.prune as prune
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer)

import lantern
from ch38.router import (compute_metrics, ensure_router, router_args,
                         ticket_splits)

tok = AutoTokenizer.from_pretrained(ensure_router())
splits = ticket_splits(tok)
for amount in (0.3, 0.5, 0.7):
    model = AutoModelForSequenceClassification.from_pretrained(
        ensure_router(), dtype=torch.float32)
    weights = [(m, "weight") for name, m in model.named_modules()
               if isinstance(m, torch.nn.Linear)
               and "transformer" in name]
    prune.global_unstructured(weights, amount=amount,
                              pruning_method=prune.L1Unstructured)
    args = router_args(lantern.work("ch55/ex2"), epochs=1,
                       learning_rate=2e-5, eval_strategy="no",
                       save_strategy="no",
                       load_best_model_at_end=False)
    trainer = Trainer(model=model, args=args,
                      train_dataset=splits["train"],
                      processing_class=tok,
                      compute_metrics=compute_metrics)
    trainer.remove_callback(PrinterCallback)
    before = trainer.predict(splits["test"]).metrics["test_accuracy"]
    trainer.train()
    for module, name in weights:
        prune.remove(module, name)
    after = trainer.predict(splits["test"]).metrics["test_accuracy"]
    w = [m.weight for m, _ in weights]
    zero = sum(int((x == 0).sum()) for x in w) / sum(
        x.numel() for x in w)
    print(f"{amount:.0%} pruned: acc {before:.3f} -> {after:.3f}"
          f" after one epoch; zeros still {zero:.1%}")
