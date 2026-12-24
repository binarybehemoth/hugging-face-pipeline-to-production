from dataclasses import dataclass

import jiwer
import numpy as np
import soundfile as sf
import transformers
from datasets import Audio, load_dataset
from transformers import (PrinterCallback, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration,
                          WhisperProcessor)

import lantern
from lantern import hw, show

minds = load_dataset("PolyAI/minds14", "en-US", split="train")
minds = minds.cast_column("audio", Audio(sampling_rate=16000))
splits = minds.train_test_split(test_size=100, seed=0)
splits["train"] = splits["train"].select(range(400))
mid = "openai/whisper-tiny"
proc = WhisperProcessor.from_pretrained(
    mid, language="english", task="transcribe")

def prepare(row):                 # 30 s of log-mel + token ids
    wave = row["audio"]["array"]
    return {"input_features": proc.feature_extractor(
                wave, sampling_rate=16000)["input_features"][0],
            "labels": proc.tokenizer(row["transcription"])
                      ["input_ids"],
            "seconds": len(wave) / 16000}

with hw.Timer() as t:
    data = splits.map(prepare, keep_in_memory=True,
                      remove_columns=minds.column_names)
secs = data["train"]["seconds"][:]
print(f"{len(data['train'])} + {len(data['test'])} clips in"
      f" {t.seconds:.0f} s; {sum(secs) / 60:.0f} min of audio,"
      f" longest {max(secs):.1f} s")
ex = data["train"][0]
print(f"{ex['seconds']:.1f} s -> input_features",
      np.shape(ex["input_features"]), "| labels begin:")
print(proc.tokenizer.decode(ex["labels"][:5]))
data = data.remove_columns("seconds")

@dataclass
class SpeechCollator:
    proc: WhisperProcessor
    start_id: int                # <|startoftranscript|>

    def __call__(self, rows):
        feats = [{"input_features": r["input_features"]}
                 for r in rows]
        batch = self.proc.feature_extractor.pad(
            feats, return_tensors="pt")
        lab = self.proc.tokenizer.pad(
            [{"input_ids": r["labels"]} for r in rows],
            return_tensors="pt")
        labels = lab["input_ids"].masked_fill(
            lab["attention_mask"].ne(1), -100)  # padding: no loss
        if (labels[:, 0] == self.start_id).all():
            labels = labels[:, 1:]         # the model prepends it
        batch["labels"] = labels
        return batch

transformers.set_seed(0)
model = WhisperForConditionalGeneration.from_pretrained(mid)
model.generation_config.language = "english"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
start = model.config.decoder_start_token_id
collate = SpeechCollator(proc, start)
b = collate([data["train"][0], data["train"][1]])
print({k: tuple(v.shape) for k, v in b.items()})

norm = proc.tokenizer.normalize        # Whisper's English rules

def wer(pred):
    ids = np.where(pred.label_ids == -100,
                   proc.tokenizer.pad_token_id, pred.label_ids)
    said = proc.batch_decode(ids, skip_special_tokens=True)
    heard = proc.batch_decode(pred.predictions,
                              skip_special_tokens=True)
    return {"wer": 100 * jiwer.wer([norm(s) for s in said],
                                   [norm(h) for h in heard]),
            "wer_raw": 100 * jiwer.wer(said, heard)}

def notes_wer():                # the shop's synthetic voice notes
    notes = lantern.data.voice_notes()
    waves = [sf.read(n["path"], dtype="float32")[0]
             for n in notes]
    x = proc.feature_extractor(waves, sampling_rate=16000,
                               return_attention_mask=True,
                               return_tensors="pt")
    model.eval()
    ids = model.generate(**x.to(model.device))
    heard = proc.batch_decode(ids, skip_special_tokens=True)
    return 100 * jiwer.wer([norm(n["text"]) for n in notes],
                           [norm(h) for h in heard])

args = Seq2SeqTrainingArguments(
    output_dir=str(lantern.work("ch41/whisper-minds")),
    num_train_epochs=3, per_device_train_batch_size=8,
    per_device_eval_batch_size=8, learning_rate=1e-5,
    warmup_steps=0.1, predict_with_generate=True,
    generation_max_length=80, save_strategy="no",
    remove_unused_columns=False, report_to="none",
    disable_tqdm=True, seed=0)
trainer = Seq2SeqTrainer(
    model=model, args=args, train_dataset=data["train"],
    eval_dataset=data["test"], data_collator=collate,
    processing_class=proc, compute_metrics=wer)
trainer.remove_callback(PrinterCallback)
before, notes_before = trainer.evaluate(), notes_wer()
with hw.peak() as p:
    out = trainer.train()
after, notes_after = trainer.evaluate(), notes_wer()
print(f"{out.global_step} steps, {p.seconds:.0f} s,"
      f" peak {p.gpu_mb:,.0f} MB")
for k in ("eval_wer", "eval_wer_raw"):
    print(f"{k:13} {before[k]:5.1f} -> {after[k]:.1f}")
print(f"voice notes (synthetic, 12): {notes_before:.1f} ->"
      f" {notes_after:.1f}")
pred = trainer.predict(data["test"].select(range(3)))
ids = np.where(pred.label_ids == -100,
               proc.tokenizer.pad_token_id, pred.label_ids)
for s, h in zip(proc.batch_decode(ids, skip_special_tokens=True),
                proc.batch_decode(pred.predictions,
                                  skip_special_tokens=True)):
    print("said: ", show.cut(s, 58))
    print("heard:", show.cut(h.strip(), 58))
