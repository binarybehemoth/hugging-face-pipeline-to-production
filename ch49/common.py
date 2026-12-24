"""Chapter 49: the short router run behind every listing."""
import contextlib
import io

from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

import lantern
from ch38.router import MODEL_ID, compute_metrics, ticket_splits

tok = AutoTokenizer.from_pretrained(MODEL_ID)
splits = ticket_splits(tok, rows=500)    # 500 train, 400 valid.
DATA = dict(train_dataset=splits["train"],
            eval_dataset=splits["validation"],
            processing_class=tok, compute_metrics=compute_metrics)
BASE = dict(num_train_epochs=2, per_device_train_batch_size=16,
            learning_rate=5e-5, logging_steps=8, seed=0,
            eval_strategy="epoch", save_strategy="no",
            disable_tqdm=True)


def run(name, seed_first=True, **settings):
    if seed_first:
        set_seed(0)                     # before the head is drawn
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=8)
    out = str(lantern.work(f"ch49/{name}"))
    args = TrainingArguments(out, run_name=name,
                             **{**BASE, **settings})
    trainer = Trainer(model, args, **DATA)
    with contextlib.redirect_stdout(io.StringIO()):  # banners
        trainer.train()
    log = trainer.state.log_history
    return [h["loss"] for h in log if "loss" in h], trainer
