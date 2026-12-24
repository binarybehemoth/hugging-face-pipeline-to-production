"""Exercise 2: a reward model trained on one fault, tested on another."""
import torch
from datasets import Dataset
from transformers import PrinterCallback
from trl import RewardConfig, RewardTrainer

import lantern
from lantern import data, hw


def rows(why):
    return Dataset.from_list([
        {"prompt": p["prompt"],
         "chosen": [{"role": "assistant", "content": p["chosen"]}],
         "rejected": [{"role": "assistant",
                       "content": p["rejected"]}]}
        for p in data.preferences() if p["why"] == why])


hw.cap_gpu_memory()
train = rows("verbose")
args = RewardConfig(
    output_dir=str(lantern.work("ch47/ex2-reward")),
    num_train_epochs=1, per_device_train_batch_size=4,
    gradient_accumulation_steps=2, max_length=512, bf16=False,
    save_strategy="no", report_to="none", disable_tqdm=True, seed=0)
trainer = RewardTrainer(model="HuggingFaceTB/SmolLM2-135M-Instruct",
                        args=args, train_dataset=train)
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
model, tok = trainer.model.eval(), trainer.processing_class
print(f"trained on {train.num_rows} verbose pairs,"
      f" {trainer.state.global_step} steps, {p.seconds:.0f} s")


@torch.no_grad()
def score(prompt, reply):
    enc = tok.apply_chat_template(prompt + reply, return_tensors="pt")
    return model(**enc.to(model.device)).logits[0, 0].item()


for why in ("verbose", "greeting", "no_source", "hedging",
            "wrong_format"):
    test = rows(why)
    right = sum(score(r["prompt"], r["chosen"])
                > score(r["prompt"], r["rejected"]) for r in test)
    print(f"{why:>12}: {right} of {test.num_rows} pairs ranked right")
