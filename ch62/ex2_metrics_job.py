# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch==2.16.0",
#     "transformers==5.27.1",
#     "trl==1.20.0",
#     "peft==0.22.0",
#     "datasets==5.2.0",
#     "accelerate==1.16.0",
# ]
#
# [tool.hf-jobs]
# flavor = "t4-small"
# timeout = "45m"
# labels = { project = "lantern" }
# ///
"""The shop assistant's fine-tune (Chapter 46) as a Job."""
import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--model",
               default="HuggingFaceTB/SmolLM2-360M-Instruct")
p.add_argument("--data", default="/input")     # a mounted folder
p.add_argument("--out", default="/out/lantern-assistant")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--max-steps", type=int, default=-1)
p.add_argument("--push-to", default=None)      # a private repo
a = p.parse_args()

files = {s: str(Path(a.data) / f"{s}.jsonl")
         for s in ("train", "validation")}
chats = load_dataset("json", data_files=files)
chats = chats.select_columns(["messages"])
tok = AutoTokenizer.from_pretrained(a.model)
tok.pad_token = "<|endoftext|>"     # padding is not the end
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
args = SFTConfig(
    output_dir=a.out, num_train_epochs=a.epochs,
    max_steps=a.max_steps, per_device_train_batch_size=8,
    learning_rate=2e-4, lr_scheduler_type="cosine",
    max_length=512, assistant_only_loss=True,
    bf16=bf16,                      # False on a T4 or a GTX 1650
    eval_strategy="epoch", logging_steps=25,
    save_strategy="no", report_to="none", disable_tqdm=True,
    hub_model_id=a.push_to, hub_private_repo=True)
trainer = SFTTrainer(
    model=a.model, args=args, processing_class=tok,
    train_dataset=chats["train"],
    eval_dataset=chats["validation"],
    peft_config=LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
print("device", trainer.args.device, "| bf16", bf16, flush=True)
trainer.train()
trainer.save_model()                # adapter and tokenizer
logs = trainer.state.log_history     # answer 2: final losses
train = [r["train_loss"] for r in logs if "train_loss" in r][-1]
evals = [r["eval_loss"] for r in logs if "eval_loss" in r][-1]
with open(os.path.join(a.out, "metrics.jsonl"), "a") as f:
    f.write(json.dumps({"train_loss": round(train, 4),
                        "eval_loss": round(evals, 4)}) + "\n")
print("saved:", " ".join(sorted(os.listdir(a.out))))
if a.push_to:
    trainer.push_to_hub(commit_message="SFT run in a Job")
