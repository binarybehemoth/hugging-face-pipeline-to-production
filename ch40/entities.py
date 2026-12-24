"""Chapter 40: the shop's entity model (token classification)."""
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict
from seqeval.metrics import f1_score, precision_score
from seqeval.metrics import recall_score
from transformers import (AutoModelForTokenClassification,
                          AutoTokenizer,
                          DataCollatorForTokenClassification,
                          PrinterCallback, Trainer,
                          TrainingArguments, pipeline, set_seed)

import lantern
from lantern import data

MODEL_ID = "distilbert/distilbert-base-uncased"
TAGS = list(data.ENTITY_TAGS)          # 11 tags, "O" first
TAG2ID = {tag: i for i, tag in enumerate(TAGS)}


def align_labels(word_ids, word_tags, label_all_tokens=True):
    """One label per word piece; -100 where no loss is wanted."""
    labels, previous = [], None
    for w in word_ids:
        if w is None:                  # [CLS], [SEP]
            labels.append(-100)
        elif w != previous:            # first piece of a word
            labels.append(TAG2ID[word_tags[w]])
        elif label_all_tokens:         # later piece: the I- tag
            tag = word_tags[w]
            labels.append(TAG2ID["O" if tag == "O"
                                 else "I-" + tag[2:]])
        else:
            labels.append(-100)
        previous = w
    return labels


def entity_splits(tok, label_all_tokens=True) -> DatasetDict:
    """The shop's entity messages, tokenized, labels aligned."""
    raw = DatasetDict({
        s: Dataset.from_list(data.ticket_entities(s))
        for s in ("train", "validation", "test")})

    def encode(batch):
        enc = tok(batch["tokens"], is_split_into_words=True,
                  truncation=True, max_length=128)
        enc["labels"] = [
            align_labels(enc.word_ids(i), tags, label_all_tokens)
            for i, tags in enumerate(batch["ner_tags"])]
        return enc

    return raw.map(encode, batched=True,
                   remove_columns=raw["train"].column_names)


def to_tags(pred_ids, label_ids):
    """Predicted and gold tag lists, where a label exists."""
    pred, gold = [], []
    for p, g in zip(pred_ids, label_ids):
        keep = g != -100
        pred.append([TAGS[i] for i in p[keep]])
        gold.append([TAGS[i] for i in g[keep]])
    return pred, gold


def compute_metrics(eval_pred) -> dict:
    """Entity-level scores (seqeval) and token accuracy."""
    logits, label_ids = eval_pred
    pred, gold = to_tags(logits.argmax(-1), label_ids)
    same = [p == g for ps, gs in zip(pred, gold)
            for p, g in zip(ps, gs)]
    return {"precision": precision_score(gold, pred),
            "recall": recall_score(gold, pred),
            "f1": f1_score(gold, pred),
            "token_accuracy": float(np.mean(same))}


def train_ner(out_dir=None, epochs=4, batch_size=16,
              learning_rate=5e-5, seed=0, label_all_tokens=True,
              **overrides) -> Trainer:
    """Fine-tune DistilBERT on the shop's entities; save it."""
    out_dir = Path(out_dir or lantern.work("ch40/entity-model"))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    splits = entity_splits(tok, label_all_tokens)
    set_seed(seed)                     # before the head is drawn
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_ID, num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)), label2id=TAG2ID)
    settings = dict(
        output_dir=str(out_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        learning_rate=learning_rate, warmup_steps=0.1,
        weight_decay=0.01, eval_strategy="epoch",
        save_strategy="no", logging_steps=50, report_to="none",
        disable_tqdm=True, seed=seed)
    settings.update(overrides)
    trainer = Trainer(
        model=model, args=TrainingArguments(**settings),
        train_dataset=splits["train"],
        eval_dataset=splits["validation"], processing_class=tok,
        data_collator=DataCollatorForTokenClassification(tok),
        compute_metrics=compute_metrics)
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    trainer.save_model()               # model and tokenizer
    return trainer


def ensure_ner() -> Path:
    """The entity model's folder; trains it when it is missing."""
    out_dir = lantern.work("ch40/entity-model")
    if not (out_dir / "config.json").exists():
        print("building ch40/entity-model: about 1 minute on a"
              " 4 GB GPU")
        train_ner(out_dir)
    return out_dir


_ner = None


def extract(texts, batch_size=32) -> list[list[dict]]:
    """Entities per text: type, text, start, end, score."""
    global _ner
    texts = list(texts)
    if not texts:
        return []
    if _ner is None:
        _ner = pipeline("token-classification",
                        model=str(ensure_ner()),
                        aggregation_strategy="simple")
    found = _ner(texts, batch_size=batch_size)
    return [[{"type": e["entity_group"],
              "text": text[e["start"]:e["end"]],
              "start": e["start"], "end": e["end"],
              "score": float(e["score"])} for e in ents]
            for text, ents in zip(texts, found)]
