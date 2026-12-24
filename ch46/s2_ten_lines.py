from transformers import ProgressCallback
from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset
from lantern import hw, show

hw.cap_gpu_memory()                   # raise instead of spilling
args = SFTConfig(output_dir=str(lantern.work("ch46/ten-lines")),
                 max_steps=30, per_device_train_batch_size=4,
                 bf16=False, report_to="none", save_strategy="no")
trainer = SFTTrainer(model="HuggingFaceTB/SmolLM2-135M-Instruct",
                     args=args,
                     train_dataset=chat_dataset()["train"])
trainer.remove_callback(ProgressCallback)  # a table, not a bar
with hw.peak() as p:
    trainer.train()

logs = [h for h in trainer.state.log_history if "loss" in h]
show.say("logged: " + ", ".join(logs[0]))
show.table([[h["step"], h["loss"], h["entropy"],
             h["mean_token_accuracy"], int(h["num_tokens"])]
            for h in logs], floats=3,
           headers=["step", "loss", "entropy", "accuracy",
                    "tokens"])
print(f"{trainer.model.dtype}, {p}")
