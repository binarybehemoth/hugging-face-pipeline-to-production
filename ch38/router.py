"""Chapter 38: the ticket router, fine-tuned with the Trainer."""
import shutil
from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, pipeline, set_seed)

import lantern
from lantern import data

MODEL_ID = "distilbert/distilbert-base-uncased"
LABELS = list(data.LABELS)


def ticket_splits(tok, rows=None) -> DatasetDict:
    """Tokenized tickets. rows: the first N training tickets,
    or a list of training tickets; None keeps all 2,000."""
    tickets = {s: data.tickets(s)
               for s in ("train", "validation", "test")}
    if rows is not None:
        tickets["train"] = (rows if isinstance(rows, list)
                            else tickets["train"][:rows])
    raw = DatasetDict({s: Dataset.from_list(t)
                       for s, t in tickets.items()})
    raw = raw.select_columns(["text", "label"]).cast_column(
        "label", ClassLabel(names=LABELS))

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=128,
                   return_token_type_ids=False)

    return raw.map(tokenize, batched=True,
                   remove_columns=["text"])


def router_args(out_dir, epochs=3, batch_size=32,
                learning_rate=5e-5, seed=0, **overrides):
    """The training arguments of the router."""
    settings = dict(
        output_dir=str(out_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        learning_rate=learning_rate, weight_decay=0.01,
        warmup_steps=0.1, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=20, report_to="none", disable_tqdm=True,
        seed=seed)
    settings.update(overrides)
    return TrainingArguments(**settings)


def compute_metrics(eval_pred) -> dict:
    """Accuracy and macro-F1 from the logits of an evaluation."""
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, pred)),
            "macro_f1": float(f1_score(labels, pred,
                                       average="macro"))}


def train_router(out_dir=None, rows=None, epochs=3,
                 batch_size=32, learning_rate=5e-5, seed=0,
                 **overrides) -> Trainer:
    """Fine-tune DistilBERT on the tickets; save the best."""
    out_dir = Path(out_dir or lantern.work("ch38/ticket-router"))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    splits = ticket_splits(tok, rows)
    set_seed(seed)             # before the new head is drawn
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})
    args = router_args(out_dir, epochs, batch_size, learning_rate,
                       seed, **overrides)
    trainer = Trainer(model=model, args=args,
                      train_dataset=splits["train"],
                      eval_dataset=splits["validation"],
                      processing_class=tok,
                      compute_metrics=compute_metrics)
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    trainer.save_model()       # the best model, into output_dir
    trainer.save_state()       # trainer_state.json: the whole log
    trainer.create_model_card(
        model_name="ticket-router", language="en",
        license="apache-2.0", finetuned_from=MODEL_ID,
        tasks="text-classification", dataset="larch-tickets")
    return trainer


def ensure_router() -> Path:
    """The router's folder; trains the router if it is missing."""
    out_dir = lantern.work("ch38/ticket-router")
    if not (out_dir / "model.safetensors").exists():
        print("building ch38/ticket-router: about 2 minutes on a"
              " 4 GB GPU (15 minutes on a CPU)")
        train_router(out_dir)
        for ckpt in out_dir.glob("checkpoint-*"):
            shutil.rmtree(ckpt)
    return out_dir


_pipe = None


def predict(texts: list[str], batch_size: int = 64) -> list[str]:
    """Label names for the texts, in order; loads it once."""
    global _pipe
    if _pipe is None:
        _pipe = pipeline("text-classification",
                         model=str(ensure_router()))
    out = _pipe(list(texts), batch_size=batch_size,
                truncation=True)
    return [o["label"] for o in out]
