from datasets import Dataset
from peft import LoraConfig
from transformers import PrinterCallback
from trl import DistillationConfig, DistillationTrainer

import lantern
from ch44.lora import test_chats
from ch46.assistant import ensure_assistant
from lantern import hw

hw.cap_gpu_memory()                  # raise instead of spilling
prompts, _ = test_chats("validation")     # 100 chat prompts
data = Dataset.from_dict({"prompt": prompts})
for kwargs in (None, {"dtype": "float32"}):
    args = DistillationConfig(
        output_dir=str(lantern.work("ch47/distill")),
        teacher_model_init_kwargs=kwargs,     # how to load it
        max_completion_length=64, per_device_train_batch_size=4,
        max_steps=3, bf16=False, save_strategy="no",
        report_to="none", disable_tqdm=True, seed=0)
    trainer = DistillationTrainer(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",   # student
        teacher_model=str(ensure_assistant()),         # 360M
        args=args, train_dataset=data,
        peft_config=LoraConfig(r=16, lora_alpha=32,
                               target_modules="all-linear",
                               task_type="CAUSAL_LM"))
    trainer.remove_callback(PrinterCallback)
    teacher = trainer.teacher_models[None]
    print("student", trainer.model.dtype, "teacher", teacher.dtype)
    try:
        with hw.peak() as p:
            out = trainer.train()
        print(f"  3 steps in {p.seconds:.0f} s, loss"
              f" {out.training_loss:.3f}, {p.gpu_mb:,.0f} MB")
    except RuntimeError as e:
        print(" ", type(e).__name__, str(e).splitlines()[0][:48])
    del trainer, teacher
    hw.free()
