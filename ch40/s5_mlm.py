import math

from datasets import Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                          DataCollatorForLanguageModeling,
                          PrinterCallback, Trainer,
                          TrainingArguments, pipeline)

import lantern
from lantern import data, hw

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForMaskedLM.from_pretrained(name)
passages = data.passages()
held_out = sorted({p["doc_id"] for p in passages})[::8]


def texts(test):
    rows = [{"text": p["text"]} for p in passages
            if (p["doc_id"] in held_out) == test]
    return Dataset.from_list(rows).map(
        lambda b: tok(b["text"], truncation=True, max_length=256),
        batched=True, remove_columns=["text"])


train, test = texts(False), texts(True)
masker = DataCollatorForLanguageModeling(tok,
                                         mlm_probability=0.15)
args = TrainingArguments(
    lantern.work("ch40/mlm"), num_train_epochs=6,
    per_device_train_batch_size=8, per_device_eval_batch_size=16,
    learning_rate=5e-5, warmup_steps=0.1, weight_decay=0.01,
    save_strategy="no", report_to="none", disable_tqdm=True,
    seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  processing_class=tok, data_collator=masker)
trainer.remove_callback(PrinterCallback)
probes = ["The handling fee is waived when the item is [MASK].",
          "Lantern Club members collect [MASK] on every order.",
          "Parcels are shipped with Pinecrest [MASK]."]


def report(when):
    losses = []                    # three fixed maskings
    for seed in (0, 1, 2):
        trainer.data_collator = DataCollatorForLanguageModeling(
            tok, mlm_probability=0.15, seed=seed)
        losses.append(trainer.evaluate(test)["eval_loss"])
    trainer.data_collator = masker
    each = ", ".join(f"{math.exp(x):.1f}" for x in losses)
    print(f"{when}: perplexity {math.exp(sum(losses) / 3):.2f}"
          f" (maskings: {each})")
    fill = pipeline("fill-mask", model=model, tokenizer=tok,
                    device=model.device)
    for i, text in enumerate(probes, 1):
        words = [r["token_str"] for r in fill(text, top_k=3)]
        print(f"  [{i}] {', '.join(words)}")


print(f"passages: {len(train)} train, {len(test)} held out")
report("before")
with hw.peak() as p:
    trainer.train()
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
report("after")
