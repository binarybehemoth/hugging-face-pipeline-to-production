from transformers import (AutoModelForQuestionAnswering,
                          PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from ch40.squad import MODEL_ID, subsets, tok, train_windows
from lantern import hw

train, _ = subsets()
windows = train.map(train_windows, batched=True,
                    remove_columns=train.column_names)
set_seed(0)                          # before the head is drawn
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID)
args = TrainingArguments(
    lantern.work("ch40/qa-model"), num_train_epochs=2,
    per_device_train_batch_size=16, learning_rate=5e-5,
    weight_decay=0.01, warmup_steps=0.1, save_strategy="no",
    logging_steps=76, report_to="none", disable_tqdm=True, seed=0)
trainer = Trainer(model=model, args=args, train_dataset=windows,
                  processing_class=tok)   # pads each batch
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
trainer.save_model()
log = trainer.state.log_history
print(f"{len(windows):,} windows, {trainer.state.global_step}"
      f" steps: {p.seconds:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")
print("loss:", [round(h["loss"], 2) for h in log if "loss" in h])
