from datasets import Dataset
from peft import LoraConfig
from transformers import PrinterCallback
from trl import DistillationConfig, DistillationTrainer

import lantern
from ch46.assistant import ensure_assistant
from lantern import data

lantern.hw.cap_gpu_memory()
prompts = [{"prompt": c["messages"][:-1]}          # system + user
           for c in data.chats("train") if c["kind"] == "answer"]
args = DistillationConfig(
    output_dir=str(lantern.work("ch55/trl-distill")),
    teacher_model_init_kwargs={"dtype": "float32"},  # see 47.6
    max_steps=10, per_device_train_batch_size=4,
    max_completion_length=64, learning_rate=1e-5, logging_steps=2,
    bf16=False, save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = DistillationTrainer(
    model="HuggingFaceTB/SmolLM2-135M-Instruct",
    teacher_model=str(ensure_assistant()),         # Chapter 46
    args=args, train_dataset=Dataset.from_list(prompts[:40]),
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"))
trainer.remove_callback(PrinterCallback)
with lantern.hw.peak() as peak:
    trainer.train()
for log in trainer.state.log_history[:-1]:
    print(f"step {log['step']:2}: loss {log['loss']:.3f},"
          f" {log['completions/mean_length']:.0f} tokens,"
          f" {log['completions/clipped_ratio']:.0%} cut at 64")
print(f"T = {args.temperature}, beta = {args.beta}; {peak}")
