from datasets import Dataset
from peft import LoraConfig
from transformers import PrinterCallback
from trl import GRPOConfig, GRPOTrainer

import lantern
from lantern import data, hw, show
from s5_rewards import style_reward

hw.cap_gpu_memory()                  # raise instead of spilling
prompts = Dataset.from_list(         # prompt-only: system + user
    [{"prompt": c["messages"][:-1]} for c in data.chats("train")
     if c["kind"] == "answer"][:400])
seen = {}


def reward(completions, **kwargs):   # records what arrives
    seen.update(kwargs, last=completions[0][0]["content"])
    return style_reward(completions)


args = GRPOConfig(
    output_dir=str(lantern.work("ch47/grpo")),
    num_generations=4,               # a group: 4 replies a prompt
    per_device_train_batch_size=4,   # completions, not prompts
    gradient_accumulation_steps=2,
    max_completion_length=64,
    learning_rate=1e-5,              # TRL's value for LoRA
    max_steps=30, logging_steps=5,
    bf16=False,                      # float32 on this card
    save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = GRPOTrainer(
    model="HuggingFaceTB/SmolLM2-360M-Instruct",   # the base
    reward_funcs=reward,
    args=args,
    train_dataset=prompts,
    peft_config=LoraConfig(
        r=16, lora_alpha=32, target_modules="all-linear",
        task_type="CAUSAL_LM"))
trainer.remove_callback(PrinterCallback)
print(f"{args.generation_batch_size} completions per round,"
      f" {args.steps_per_generation} micro-batches per round")

with hw.peak() as p:
    trainer.train()
steps, sec = trainer.state.global_step, p.seconds
print(f"{steps} steps in {sec:.0f} s ({sec / steps:.1f} s a step),"
      f" peak GPU {p.gpu_mb:,.0f} MB")
show.table([[h["step"], h["reward"], h["reward_std"],
             h["frac_reward_zero_std"],
             h["completions/mean_length"]]
            for h in trainer.state.log_history if "reward" in h],
           headers=["step", "reward", "std", "zero-std",
                    "tokens"])
show.say("keyword arguments: " + ", ".join(
    sorted(k for k in seen if k != "last")))
show.say("last completion: "
         + show.safe(seen["last"]).replace("\n", " | "))
