import math

from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForLanguageModeling,
                          PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import data, hw, show

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
row = tok("Lantern Club points never expire." + tok.eos_token)
for pad in (tok.pad_token, "<|endoftext|>"):
    tok.pad_token = pad
    collate = DataCollatorForLanguageModeling(tok, mlm=False)
    labels = collate([row])["labels"]
    print(f"pad {pad!r:16} id {tok.pad_token_id}: last labels"
          f" {labels[0, -2:].tolist()}")
tok.pad_token = "<|endoftext|>"      # the fix: not the EOS

set_seed(0)
model = AutoModelForCausalLM.from_pretrained(name)
passages = data.passages()
held_out = sorted({p["doc_id"] for p in passages})[::8]


def texts(test):
    rows = [{"text": p["text"] + tok.eos_token} for p in passages
            if (p["doc_id"] in held_out) == test]
    return Dataset.from_list(rows).map(
        lambda b: tok(b["text"], truncation=True, max_length=256),
        batched=True, remove_columns=["text"])


args = TrainingArguments(
    lantern.work("ch40/clm"), num_train_epochs=2,
    per_device_train_batch_size=4, per_device_eval_batch_size=8,
    learning_rate=5e-5, save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = Trainer(
    model=model, args=args, train_dataset=texts(False),
    eval_dataset=texts(True), processing_class=tok,
    data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
trainer.remove_callback(PrinterCallback)
prompt = tok("Returns and Exchanges Policy: How long do I have",
             return_tensors="pt").to(model.device)


def report(when):
    ppl = math.exp(trainer.evaluate()["eval_loss"])
    out = model.generate(**prompt, max_new_tokens=28,
                         do_sample=False)   # greedy
    new = out[0, prompt["input_ids"].shape[1]:]
    show.say(f"{when} ({model.dtype}): perplexity {ppl:.2f} |"
             f" {tok.decode(new, skip_special_tokens=True)!r}")


report("before")
with hw.peak() as p:
    trainer.train()
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
report("after")
