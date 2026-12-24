from peft import LoraConfig
from transformers import AutoTokenizer, PrinterCallback
from trl import DPOConfig, DPOTrainer

import lantern
from ch36.build import preference_dataset
from ch44.lora import replies, style_report, test_chats
from ch46.assistant import ensure_assistant
from lantern import hw, show

hw.cap_gpu_memory()                  # raise instead of spilling
sft = str(ensure_assistant())        # the merged SFT assistant
pairs = preference_dataset()         # 360 / 40 pairs
tok = AutoTokenizer.from_pretrained(sft)
args = DPOConfig(
    output_dir=str(lantern.work("ch47/dpo")),
    beta=0.1,                        # how far it may move
    learning_rate=5e-6,              # TRL's value for LoRA
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # 8 pairs a step
    per_device_eval_batch_size=2,
    max_length=512,
    bf16=False,                      # float32 on this card
    eval_strategy="steps", eval_steps=15, logging_steps=15,
    save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = DPOTrainer(
    model=sft,                       # loads in float32
    args=args,
    train_dataset=pairs["train"],
    eval_dataset=pairs["test"],
    processing_class=tok,
    peft_config=LoraConfig(          # a fresh adapter
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
trainer.remove_callback(PrinterCallback)
print(trainer.model.device, trainer.model.dtype)
show.say("columns: " + ", ".join(trainer.train_dataset.column_names))

before = trainer.evaluate()          # policy = reference
with hw.peak() as p:
    trainer.train()
print(f"{trainer.state.global_step} steps in {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
logs = trainer.state.log_history
loss = {h["step"]: h["loss"] for h in logs if "loss" in h}
evals = [dict(before, step=0)] + [h for h in logs
                                  if "eval_loss" in h]
show.table([[h["step"], loss.get(h["step"]), h["eval_loss"],
             h["eval_rewards/accuracies"],
             h["eval_rewards/margins"]] for h in evals],
           headers=["step", "loss", "eval loss", "accuracy",
                    "margin"])

model = trainer.model.eval()         # the SFT model + adapter
prompts, refs = test_chats()         # 100 held-out questions
dpo = replies(model, tok, prompts)
with model.disable_adapter():        # exactly the reference
    sft_out = replies(model, tok, prompts)
a, b = style_report(sft_out, refs), style_report(dpo, refs)
show.table([[k, a[k], b[k]] for k in a], floats=2,
           headers=["on 100 test chats", "SFT", "SFT + DPO"])
same = [x == y for x, y in zip(sft_out, dpo)]
print(f"replies word for word the same: {sum(same)} of 100")
for x, y in zip(sft_out, dpo):
    if x != y:                       # the first that changed
        show.say("SFT: " + show.safe(x).replace("\n", " | "))
        show.say("DPO: " + show.safe(y).replace("\n", " | "))
        break
