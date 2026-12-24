import numpy as np
from datasets import Dataset, DatasetDict
from rouge_score import rouge_scorer
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, PrinterCallback,
                          Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

import lantern
from lantern import data, hw, show

name = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)
passages = {p["id"]: p["text"] for p in data.passages()}


def rows(split):
    return [{"source": f"question: {r['question']} context: "
                       f"{passages[r['passage_id']]}",
             "target": r["answer"]} for r in data.qa(split)]


def encode(batch):
    enc = tok(batch["source"], max_length=384, truncation=True)
    target = tok(text_target=batch["target"], max_length=64,
                 truncation=True)
    enc["labels"] = target["input_ids"]
    return enc


pairs = DatasetDict({s: Dataset.from_list(rows(s))
                     for s in ("train", "validation")})
pairs = pairs.map(encode, batched=True,
                  remove_columns=["source", "target"])
collate = DataCollatorForSeq2Seq(tok, model=model)
batch = collate([pairs["train"][i] for i in range(2)])
for key, value in batch.items():      # row 0 is the shorter one
    row = value[0].tolist()
    print(f"{key:17} {str(tuple(value.shape)):9}"
          f" {row[:3]} ... {row[-3:]}")

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def compute_metrics(pred):
    ids = np.where(pred.predictions != -100, pred.predictions,
                   tok.pad_token_id)    # generated ids, padded
    gold = np.where(pred.label_ids != -100, pred.label_ids,
                    tok.pad_token_id)
    texts = tok.batch_decode(ids, skip_special_tokens=True)
    refs = tok.batch_decode(gold, skip_special_tokens=True)
    rouge = [scorer.score(r, t)["rougeL"].fmeasure
             for t, r in zip(texts, refs)]
    return {"rougeL": np.mean(rouge),
            "words": np.mean([len(t.split()) for t in texts])}


args = Seq2SeqTrainingArguments(
    lantern.work("ch40/t5"), num_train_epochs=2,
    per_device_train_batch_size=8, per_device_eval_batch_size=16,
    learning_rate=3e-4, predict_with_generate=True,
    generation_max_length=64, save_strategy="no",
    report_to="none", disable_tqdm=True, seed=0)
trainer = Seq2SeqTrainer(
    model=model, args=args, train_dataset=pairs["train"],
    eval_dataset=pairs["validation"], processing_class=tok,
    data_collator=collate, compute_metrics=compute_metrics)
trainer.remove_callback(PrinterCallback)
before = trainer.evaluate()
with hw.peak() as p:
    trainer.train()
after = trainer.evaluate()
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
for when, m in (("before", before), ("after", after)):
    print(f"{when:6}: ROUGE-L {m['eval_rougeL']:.3f},"
          f" {m['eval_words']:.1f} words, loss"
          f" {m['eval_loss']:.3f}, {m['eval_runtime']:.0f} s")
pred = trainer.predict(pairs["validation"].select(range(2)))
for ids, row in zip(pred.predictions, rows("validation")):
    show.say("model: " + tok.decode(ids[ids != -100],
                                    skip_special_tokens=True))
    show.say("gold:  " + row["target"])
