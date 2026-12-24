from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, DataCollatorWithPadding,
                          PrinterCallback, Trainer,
                          TrainerCallback, TrainingArguments)

import lantern
from ch38.router import MODEL_ID, ticket_splits
from lantern import hw

hw.cap_gpu_memory()                            # 42.2
tok = AutoTokenizer.from_pretrained(MODEL_ID)
train = ticket_splits(tok, rows=1024)["train"]
collate = DataCollatorWithPadding(tok, padding="max_length",
                                  max_length=128)

class Tries(TrainerCallback):          # runs at every attempt
    sizes = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.sizes.append(state.train_batch_size)

args = TrainingArguments(
    output_dir=str(lantern.work("ch42/autobatch")),
    per_device_train_batch_size=128, auto_find_batch_size=True,
    max_steps=4, save_strategy="no", logging_strategy="no",
    report_to="none", disable_tqdm=True)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=8)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  data_collator=collate, callbacks=[Tries()])
trainer.remove_callback(PrinterCallback)       # no log lines
with hw.peak() as p:
    trainer.train()
print("tried:", Tries.sizes)
print(f"trained at {Tries.sizes[-1]}: {p}")
