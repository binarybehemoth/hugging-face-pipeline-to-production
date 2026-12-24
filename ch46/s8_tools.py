import torch
from datasets import concatenate_datasets
from peft import LoraConfig
from transformers import BitsAndBytesConfig, ProgressCallback
from trl import SFTConfig, SFTTrainer

import lantern
from ch19.agent import CASE_IDS, score_first_call, step
from ch19.agent import template_for
from ch36.build import tool_dataset
from lantern import data, hw, shop, show

hw.cap_gpu_memory()
by_id = {c["id"]: c for c in data.tool_calls()}
gold = [by_id[i] for i in CASE_IDS]       # Chapter 19's 20 cases
asks = {c["messages"][1]["content"] for c in gold}
parts = tool_dataset()                    # 200 + 40 conversations
rows = concatenate_datasets([parts["train"], parts["test"]])
train = rows.filter(lambda r: r["messages"][1]["content"]
                    not in asks)          # keep the test unseen
print(len(train), "conversations to train on; columns:",
      train.column_names)

args = SFTConfig(
    output_dir=str(lantern.work("ch46/tools-adapter")),
    num_train_epochs=1, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, learning_rate=2e-4,
    lr_scheduler_type="cosine", warmup_steps=0.05,
    max_length=1600, assistant_only_loss=True, bf16=False,
    logging_steps=10, save_strategy="no", report_to="none",
    seed=0)
trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B", args=args, train_dataset=train,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32),
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"))
trainer.remove_callback(ProgressCallback)
tok = trainer.processing_class
before = score_first_call(trainer.model, tok, gold)  # B is zero

with hw.peak() as p:
    trainer.train()
trainer.model.eval()
after = score_first_call(trainer.model, tok, gold)
trainer.save_model(args.output_dir)
logs = [h for h in trainer.state.log_history if "loss" in h]
print(f"{trainer.state.global_step} steps, {p};"
      f" loss {logs[0]['loss']:.2f} -> {logs[-1]['loss']:.2f}")
keys = ["right_tool", "missed_call", "needless_call",
        "wrong_tool", "seconds_per_case"]
table = [[k, before[k], after[k]] for k in keys]
for kind, (right, n) in before["by_kind"].items():
    now = after["by_kind"][kind][0]
    table.append([f"right, '{kind}' cases", f"{right}/{n}",
                  f"{now}/{n}"])
show.table(table, headers=["first call, 20 cases", "before",
                           "after"], floats=1)
case = by_id["TC-008"]
reply = step(trainer.model, tok, case["messages"][:2], shop.TOOLS,
             template_for(tok))
call = (reply.get("tool_calls") or [{}])[0].get("function")
show.say(f"TC-008 {case['messages'][1]['content']!r} -> {call}")
