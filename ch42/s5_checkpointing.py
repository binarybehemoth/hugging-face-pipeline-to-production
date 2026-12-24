import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          PrinterCallback, Trainer, TrainingArguments)

import lantern
from lantern import data, hw

hw.cap_gpu_memory()                            # 42.2
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
ids = tok(" ".join(p["text"] for p in data.passages()[:250]))
ids = ids["input_ids"]

def run(rows, seq, on):
    blocks = [ids[i:i + seq] for i in range(0, rows * seq * 6, seq)]
    train = Dataset.from_list([{"input_ids": b, "labels": b}
                               for b in blocks])
    model = AutoModelForCausalLM.from_pretrained(repo)  # bfloat16
    args = TrainingArguments(
        output_dir=str(lantern.work("ch42/checkpointing")),
        per_device_train_batch_size=rows, max_steps=6,
        activation_checkpointing=on, save_strategy="no",
        logging_strategy="no", report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=train)
    trainer.remove_callback(PrinterCallback)
    try:
        with hw.peak() as p:
            trainer.train()
        result = f"peak {p.gpu_mb:,.0f} MB, {p.seconds:.1f} s"
    except torch.OutOfMemoryError:
        result = "OutOfMemoryError"
    print(f"{rows} x {seq}, activation_checkpointing={on}: {result}")
    del trainer, model
    hw.free()

for rows, seq in ((4, 256), (4, 512)):
    for on in (False, True):
        run(rows, seq, on)
