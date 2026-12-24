import shutil

from datasets import ClassLabel, Dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import data, hw, show

name = "distilbert/distilbert-base-uncased"
labels = list(data.LABELS)
tok = AutoTokenizer.from_pretrained(name)

def tickets(split):
    rows = [{"text": r["text"], "label": r["label"]}
            for r in data.tickets(split)]
    ds = Dataset.from_list(rows).cast_column(
        "label", ClassLabel(names=labels))
    return ds.map(lambda b: tok(b["text"], truncation=True,
                                max_length=128),
                  batched=True, remove_columns=["text"])

train, test = tickets("train"), tickets("test")

def metrics(p):
    y = p.predictions.argmax(-1)
    return {"acc": accuracy_score(p.label_ids, y),
            "f1": f1_score(p.label_ids, y, average="macro")}

def build(way):
    set_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(labels))
    if way == "head only":
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("pre_classifier",
                                            "classifier"))
    elif way == "LoRA r=8":
        config = LoraConfig(task_type="SEQ_CLS", r=8,
                            lora_alpha=16, lora_dropout=0.1,
                            target_modules=["q_lin", "v_lin"])
        model = get_peft_model(model, config)
    return model

hw.cap_gpu_memory()
rows = []
for way, lr in [("head only", 1e-3), ("LoRA r=8", 5e-4),
                ("everything", 5e-5)]:
    model = build(way)
    out = lantern.work("ch37/" + way.split()[0].lower())
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=3,
        per_device_train_batch_size=32, learning_rate=lr,
        weight_decay=0.01, warmup_steps=0.1, save_strategy="no",
        report_to="none", seed=0, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      processing_class=tok, compute_metrics=metrics)
    trainer.remove_callback(PrinterCallback)
    with hw.peak() as p:
        trainer.train()
    score = trainer.evaluate(test)
    trainer.save_model(str(out))
    mb = sum(f.stat().st_size for f in out.glob("*.safetensors"))
    rows.append([way, f"{hw.count(model)['trainable']:,}",
                 round(p.seconds), round(p.gpu_mb),
                 score["eval_acc"], score["eval_f1"],
                 f"{mb / 2**20:.1f}"])
    shutil.rmtree(out)
    del model, trainer
    hw.free()
show.table(rows, align="lrrrrrr", headers=[
    "way", "trainable", "s", "peak MB", "acc", "F1", "file MB"])
