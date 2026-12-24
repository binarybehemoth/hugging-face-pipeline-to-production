import torch
from transformers import PrinterCallback
from trl import RewardConfig, RewardTrainer

import lantern
from ch36.build import preference_dataset
from lantern import hw

hw.cap_gpu_memory()                  # raise instead of spilling
pairs = preference_dataset()         # 360 / 40 pairs
args = RewardConfig(
    output_dir=str(lantern.work("ch47/reward")),
    num_train_epochs=1, per_device_train_batch_size=4,
    gradient_accumulation_steps=2, max_length=512,
    bf16=False,                      # float32 on this card
    logging_steps=15, save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = RewardTrainer(
    model="HuggingFaceTB/SmolLM2-135M-Instruct",
    args=args, train_dataset=pairs["train"])
trainer.remove_callback(PrinterCallback)
model, tok = trainer.model, trainer.processing_class
print(type(model).__name__, "head:", model.score)
with hw.peak() as p:
    trainer.train()
losses = [h["loss"] for h in trainer.state.log_history
          if "loss" in h]
print(f"{trainer.state.global_step} steps in {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB; loss",
      " ".join(f"{x:.1e}" for x in losses))


@torch.no_grad()
def score(prompt, reply):            # one number per conversation
    enc = tok.apply_chat_template(prompt + reply,
                                  return_tensors="pt")
    return model(**enc.to(model.device)).logits[0, 0].item()


model.eval()
right = sum(score(r["prompt"], r["chosen"])
            > score(r["prompt"], r["rejected"])
            for r in pairs["test"])
print(f"held-out pairs ranked right: {right} of 40")
row = pairs["test"][0]
hack = [{"role": "assistant", "content": "Yes.\n[hb-001]"}]
for name, reply in (("chosen", row["chosen"]),
                    ("rejected", row["rejected"]),
                    ("'Yes.' and a tag", hack)):
    print(f"{name:>16}: {score(row['prompt'], reply):6.2f}")
