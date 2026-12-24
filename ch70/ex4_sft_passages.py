"""Exercise 4 (challenge): fine-tune the 360M model on 300 chats
whose user turn holds the three retrieved passages, then measure
it as s6_abstain.py measures the generators."""
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          PrinterCallback)
from trl import SFTTrainer

import lantern
from ch46.assistant import MODEL_ID, sft_config
from ch48.retriever import ensure_retriever
from ch70.search import HandbookSearch, tally
from lantern import data, hw

cap = hw.cap_gpu_memory()             # fail instead of spilling
hs = HandbookSearch(ensure_retriever())
chats = []
for r in data.qa("train"):
    found = hs.search(r["question"])
    if r["doc_id"] not in {p["doc_id"] for p in found}:
        continue                       # the tag must be citable
    msgs = hs.messages(r["question"], found)
    msgs.append({"role": "assistant",
                 "content": f"{r['answer']}\n[{r['doc_id']}]"})
    chats.append({"messages": msgs})
    if len(chats) == 300:
        break
print("training chats:", len(chats), "| GPU cap MB:", cap)
del hs                                 # free the search models
hw.free()

out = lantern.work("ch70/rag-adapter")
args = sft_config(out, epochs=1)
args.max_length = 1024                 # three passages: ~700 tokens
args.per_device_train_batch_size = 1
args.gradient_accumulation_steps = 8
args.eval_strategy = "no"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = "<|endoftext|>"
trainer = SFTTrainer(
    model=MODEL_ID, args=args, train_dataset=Dataset.from_list(chats),
    processing_class=tok,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"))
trainer.remove_callback(PrinterCallback)
with hw.peak() as peak:
    trainer.train()
print(f"{trainer.state.global_step} steps, {peak}")
merged = trainer.model.merge_and_unload().to(torch.bfloat16)
merged.config.use_cache = True
folder = lantern.work("ch70/rag-merged")
merged.save_pretrained(folder)
tok.save_pretrained(folder)
del trainer, merged
hw.free()

gold = data.questions()
hs = HandbookSearch(ensure_retriever())
tok = AutoTokenizer.from_pretrained(folder, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(folder, device_map="auto")
with hw.peak() as peak:
    res = hs.answer([q["question"] for q in gold], model, tok)
n = tally(res, gold)
print("tuned on passages:", n, f"{peak.seconds / 80:.1f} s/q")
style = sum(data.check_style(r["answer"])["ok"] for r in res)
print("house style:", style, "of 80")
lantern.work("ch70/answers-rag.json").write_text(
    json.dumps(res), encoding="utf-8")
