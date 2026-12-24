"""Exercise 4: GRPO from the Chapter 46 assistant, rewarding the RIGHT tag."""
import statistics

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, PrinterCallback
from trl import GRPOConfig, GRPOTrainer

import lantern
from ch44.lora import replies, style_report, test_chats
from ch46.assistant import ensure_assistant
from ex3_right_tag import right_tag_reward
from lantern import data, hw
from s5_rewards import style_reward

hw.cap_gpu_memory()
sft = str(ensure_assistant())
prompts = Dataset.from_list(
    [{"prompt": c["messages"][:-1], "source": c["source"]}
     for c in data.chats("train") if c["kind"] == "answer"][:400])
rounds = []


def tag_reward(completions, source, **kwargs):
    scores = right_tag_reward(completions, source)
    rounds.append(statistics.mean(scores))
    return scores


args = GRPOConfig(
    output_dir=str(lantern.work("ch47/ex4-grpo")),
    num_generations=4, per_device_train_batch_size=4,
    gradient_accumulation_steps=2, max_completion_length=64,
    learning_rate=1e-5, max_steps=30, logging_steps=5, bf16=False,
    save_strategy="no", report_to="none", disable_tqdm=True, seed=0)
trainer = GRPOTrainer(
    model=sft, reward_funcs=[style_reward, tag_reward], args=args,
    train_dataset=prompts,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"))
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
print(f"30 steps in {p.seconds:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")
for h in trainer.state.log_history:
    if "reward" in h:
        print(f"step {h['step']:2}: reward {h['reward']:.3f},"
              f" right tag {h['rewards/tag_reward/mean']:.3f},"
              f" zero-std {h['frac_reward_zero_std']:.2f}")
print("right-tag share per round, first 5:",
      [round(x, 2) for x in rounds[:5]], "last 5:",
      [round(x, 2) for x in rounds[-5:]])

tok = AutoTokenizer.from_pretrained(sft)
test_prompts, refs = test_chats()
model = trainer.model.eval()
after = style_report(replies(model, tok, test_prompts), refs)
with model.disable_adapter():
    before = style_report(replies(model, tok, test_prompts), refs)
for k in before:
    print(f"{k:18} {before[k]:6.2f} -> {after[k]:6.2f}")
