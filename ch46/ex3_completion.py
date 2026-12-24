"""Exercise 3: the same 4 chats as prompt/completion rows, without
assistant_only_loss: tokens in the loss (CPU)."""
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset

M = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(M)
chats = chat_dataset()["train"].select(range(16))
pairs = chats.map(lambda r: {"prompt": r["messages"][:-1],
                             "completion": r["messages"][-1:]},
                  remove_columns=["messages"])
args = SFTConfig(output_dir=str(lantern.work("ch46/masks")),
                 use_cpu=True, bf16=False, report_to="none")
trainer = SFTTrainer(model=M, args=args, train_dataset=pairs,
                     processing_class=tok)
print("completion_only_loss resolved to", trainer.completion_only_loss)
batch = trainer.data_collator([trainer.train_dataset[i]
                               for i in range(4)])
labels = batch["labels"]
print(f"{(labels != -100).sum()} of {batch['attention_mask'].sum()}"
      " tokens in the loss")
kept = batch["input_ids"][0][labels[0] != -100]
print(repr(tok.decode(kept)))
