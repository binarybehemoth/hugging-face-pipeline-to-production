import torch
from transformers import ProgressCallback
from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset
from lantern import hw, show

hw.cap_gpu_memory()
print("compute capability:", torch.cuda.get_device_capability())
chats = chat_dataset()["train"].select(range(48))


def three_steps(**settings):
    hw.free()                          # drop a failed attempt
    args = SFTConfig(output_dir=str(lantern.work("ch46/bf16")),
                     max_steps=3, per_device_train_batch_size=4,
                     report_to="none", save_strategy="no",
                     **settings)
    trainer = SFTTrainer(
        model="HuggingFaceTB/SmolLM2-135M-Instruct", args=args,
        train_dataset=chats)
    trainer.remove_callback(ProgressCallback)
    with hw.peak() as p:
        trainer.train()
    return (f"bf16={args.bf16}, {trainer.model.dtype}:"
            f" {p.gpu_mb:,.0f} MB, {p.seconds:.1f} s")


for settings in ({}, {"bf16": False}):
    try:
        print("OK", three_steps(**settings))
    except RuntimeError as e:
        show.say(f"{type(e).__name__}: {str(e).splitlines()[0]}")
