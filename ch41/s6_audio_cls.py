import torch
import transformers
from datasets import Audio, load_dataset
from sklearn.metrics import f1_score
from transformers import (AutoFeatureExtractor,
                          AutoModelForAudioClassification,
                          PrinterCallback, Trainer,
                          TrainingArguments)

import lantern
from lantern import hw, show

minds = load_dataset("PolyAI/minds14", "en-US", split="train")
minds = minds.cast_column("audio", Audio(sampling_rate=16000))
names = minds.features["intent_class"].names
splits = minds.train_test_split(test_size=100, seed=0,
                                stratify_by_column="intent_class")
mid = "openai/whisper-tiny"
fe = AutoFeatureExtractor.from_pretrained(mid)

def prepare(batch):
    waves = [a["array"] for a in batch["audio"]]
    x = fe(waves, sampling_rate=16000)
    return {"input_features": x["input_features"],
            "labels": batch["intent_class"]}

data = splits.map(prepare, batched=True, keep_in_memory=True,
                  remove_columns=minds.column_names)
transformers.set_seed(0)
model = AutoModelForAudioClassification.from_pretrained(
    mid, id2label=dict(enumerate(names)),
    label2id={c: i for i, c in enumerate(names)})
new = {n.split(".")[0] for n, _ in model.named_parameters()
       if not n.startswith("encoder")}
millions = model.num_parameters() / 1e6
print(type(model).__name__, f"{millions:.1f}M, new:",
      *sorted(new))
try:
    model(input_features=torch.zeros(1, 80, 1000))   # 10 s
except ValueError as e:
    show.say(f"{type(e).__name__}: {e}")

def metrics(p):
    guess = p.predictions.argmax(-1)
    return {"accuracy": (guess == p.label_ids).mean(),
            "macro_f1": f1_score(p.label_ids, guess,
                                 average="macro")}

args = TrainingArguments(
    output_dir=str(lantern.work("ch41/minds-intents")),
    num_train_epochs=5, per_device_train_batch_size=8,
    per_device_eval_batch_size=16, learning_rate=1e-4,
    warmup_steps=0.1, eval_strategy="epoch", save_strategy="no",
    report_to="none", disable_tqdm=True, seed=0)
trainer = Trainer(model=model, args=args, compute_metrics=metrics,
                  train_dataset=data["train"],
                  eval_dataset=data["test"], processing_class=fe)
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    out = trainer.train()
evals = [h for h in trainer.state.log_history if "eval_loss" in h]
print(f"{out.global_step} steps, {p.seconds:.0f} s, peak"
      f" {p.gpu_mb:,.0f} MB")
print("accuracy by epoch:",
      *[f"{h['eval_accuracy']:.2f}" for h in evals])
print(f"macro-F1 {evals[-1]['eval_macro_f1']:.3f};"
      f" chance 1/{len(names)} = {1 / len(names):.3f}")
