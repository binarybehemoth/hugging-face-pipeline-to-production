from collections import Counter

import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor, PrinterCallback, Trainer,
                          TrainingArguments)

import lantern
from lantern import hw, show

cap = hw.cap_gpu_memory()           # raise instead of spilling
beans = load_dataset("AI-Lab-Makerere/beans")
names = [n.replace("_", " ")
         for n in beans["train"].features["labels"].names]
question = ("Which disease does this bean leaf show? Answer with"
            " one of: angular leaf spot, bean rust, healthy.")
mid = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(mid)
transformers.set_seed(0)
model = AutoModelForImageTextToText.from_pretrained(
    mid, device_map="auto")

def chat(label=None):             # the prompt, or prompt + answer
    msgs = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    if label is not None:
        msgs.append({"role": "assistant", "content": [
            {"type": "text", "text": names[label]}]})
    return proc.apply_chat_template(
        msgs, add_generation_prompt=label is None)

def encode(rows, texts, side, **kw):
    proc.tokenizer.padding_side = side
    return proc(text=texts, images=[[im] for im in rows["image"]],
                do_image_splitting=False, padding=True,
                return_tensors="pt", **kw)

n_prompt = encode(beans["test"].select([0]), [chat()],
                  "right")["input_ids"].shape[1]

def collate(rows):
    rows = {"image": [r["image"] for r in rows],
            "labels": [r["labels"] for r in rows]}
    enc = encode(rows, [chat(y) for y in rows["labels"]], "right")
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100     # question and 64 image tokens
    labels[enc["attention_mask"] == 0] = -100           # padding
    enc["labels"] = labels
    return enc

b = collate([beans["train"][0], beans["train"][1]])
taught = b["input_ids"][0][b["labels"][0] != -100]
print(f"prompt {n_prompt} tokens; taught:",
      repr(proc.decode(taught)))

def test_accuracy(batch=16):
    model.eval()
    test, right, said = beans["test"], 0, Counter()
    for i in range(0, len(test), batch):
        rows = test.select(range(i, min(i + batch, len(test))))
        enc = encode(rows, [chat()] * len(rows), "left")
        with torch.no_grad():
            out = model.generate(**enc.to(model.device),
                                 max_new_tokens=8,
                                 do_sample=False)    # greedy
        new = out[:, enc["input_ids"].shape[1]:]
        for text, y in zip(proc.batch_decode(
                new, skip_special_tokens=True), rows["labels"]):
            said[text.strip().lower()] += 1
            right += names[y] in text.lower()
    return right / len(test), ", ".join(
        f"{text!r} {n}" for text, n in said.most_common(3))

before, said = test_accuracy()
show.say(f"before: test accuracy {before:.3f}; answers {said}")
lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                  target_modules=r".*text_model.*\.[qkvo]_proj")
model = get_peft_model(model, lora)
trainable, total = model.get_nb_trainable_parameters()
print(f"LoRA: {trainable:,} of {total:,} weights train"
      f" ({trainable / total:.2%})")
args = TrainingArguments(
    output_dir=str(lantern.work("ch41/smolvlm-beans")),
    num_train_epochs=1, per_device_train_batch_size=4,
    learning_rate=2e-4, warmup_steps=0.1, logging_steps=25,
    save_strategy="no", remove_unused_columns=False,
    report_to="none", disable_tqdm=True, seed=0)
photos = beans["train"].shuffle(seed=0).select(range(500))
trainer = Trainer(model=model, args=args, train_dataset=photos,
                  data_collator=collate)
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    out = trainer.train()
log = trainer.state.log_history
loss = [h["loss"] for h in log if "loss" in h]
print(f"{out.global_step} steps, {p.seconds:.0f} s, peak"
      f" {p.gpu_mb:,.0f} MB, loss {loss[0]:.2f} ->"
      f" {loss[-1]:.2f}")
after, said = test_accuracy()
show.say(f"after: test accuracy {after:.3f}; answers {said}")

two = beans["train"].select([0, 1])        # default resolution
enc = proc(text=[chat(y) for y in two["labels"]],
           images=[[im] for im in two["image"]], padding=True,
           return_tensors="pt").to(model.device)
try:
    model.train()
    model(**enc, labels=enc["input_ids"]).loss.backward()
except torch.OutOfMemoryError as e:
    print(f"with splitting: {tuple(enc['input_ids'].shape)} ids,"
          f" cap {cap:,.0f} MB -> {type(e).__name__}")
else:
    print("with splitting: the step fit under the cap")
