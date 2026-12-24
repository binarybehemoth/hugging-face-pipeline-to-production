import tempfile

from datasets import Dataset
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, Trainer,
                          TrainingArguments, logging)

from ch38.router import MODEL_ID, ticket_splits
from lantern import data, show

logging.set_verbosity_error()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
good = ticket_splits(tok, rows=16)["train"]
raw = Dataset.from_list(data.tickets("train")[:16]).map(
    lambda b: tok(b["text"]), batched=True)

def args(**kw):
    return TrainingArguments(
        output_dir=tempfile.mkdtemp(), max_steps=1, use_cpu=True,
        report_to="none", disable_tqdm=True, **kw)

def fit(train=good, labels=8, **kw):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=labels)
    Trainer(model=model, args=args(), train_dataset=train,
            **kw).train()

mistakes = {
    "labels left as strings": lambda: fit(
        raw, processing_class=tok),
    "no processing_class": lambda: fit(good),
    "num_labels left at 2": lambda: fit(labels=2,
                                        processing_class=tok),
    "tokenizer= (the old name)": lambda: fit(tokenizer=tok),
}
for name, mistake in mistakes.items():
    try:
        mistake()
        print(f"{name}: no error")
    except Exception as e:
        print(f"{name}: {type(e).__name__}")
        print("   ", show.cut(str(e).splitlines()[0], 58))
