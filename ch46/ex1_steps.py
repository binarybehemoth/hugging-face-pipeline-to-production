"""Exercise 1: optimizer steps of the assistant's run, and of a
run with batch 2 x accumulation 4 (CPU; the 135M model stands in,
the step count does not depend on the model)."""
import math

from trl import SFTTrainer

from ch36.build import chat_dataset
from ch46.assistant import sft_config

chats = chat_dataset()
for batch, accum in ((4, 2), (2, 4)):
    args = sft_config("ex1-unused")
    args.per_device_train_batch_size = batch
    args.gradient_accumulation_steps = accum
    args.use_cpu, args.bf16 = True, False
    trainer = SFTTrainer(model="HuggingFaceTB/SmolLM2-135M-Instruct",
                         args=args, train_dataset=chats["train"],
                         eval_dataset=chats["validation"])
    loader = trainer.get_train_dataloader()
    per_epoch = math.ceil(len(loader) / accum)
    print(f"batch {batch} x accumulation {accum}: {len(loader)}"
          f" batches an epoch -> {per_epoch} optimizer steps,"
          f" {per_epoch * args.num_train_epochs:.0f} in 2 epochs")
