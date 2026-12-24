import time

import jiwer
import numpy as np
from datasets import load_dataset
from transformers import AutoProcessor, pipeline
from transformers.models.whisper.english_normalizer import (
    EnglishTextNormalizer)

from lantern import show

MODEL = "openai/whisper-tiny"
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy",
                  "clean", split="validation").select(range(12))
gap = np.zeros(8000, dtype=np.float32)    # 0.5 s of silence
parts = []
for row in ds:
    parts += [row["audio"].get_all_samples().data[0].numpy(), gap]
long = np.concatenate(parts)              # 136.5 s

asr = pipeline("automatic-speech-recognition", model=MODEL)
try:
    asr(long)
except ValueError as e:
    show.say(f"{type(e).__name__}: {str(e).split(' which')[0]}")
processor = AutoProcessor.from_pretrained(MODEL)
model = asr.model
inputs = processor(long, sampling_rate=16000, truncation=False,
                   padding="longest", return_attention_mask=True,
                   return_tensors="pt").to(model.device)
print("input_features", tuple(inputs["input_features"].shape))
ids = model.generate(**inputs, return_timestamps=True,
                     language="english", task="transcribe")
text = processor.batch_decode(ids, skip_special_tokens=True)[0]
print(len(text.split()), "words:", text[:40], "...")

norm = EnglishTextNormalizer(
    processor.tokenizer.english_spelling_normalizer)
ref = norm(" ".join(ds["text"]))


def by_hand():
    out = model.generate(**inputs, return_timestamps=True,
                         language="english", task="transcribe")
    return processor.batch_decode(out, skip_special_tokens=True)[0]


routes = {
    "pipeline, timestamps":
        lambda: asr(long.copy(), return_timestamps=True)["text"],
    "chunks of 30 s": lambda: asr(long.copy(), chunk_length_s=30,
                                  ignore_warning=True)["text"],
    "chunks of 30 s, batch 4": lambda: asr(
        long.copy(), chunk_length_s=30, batch_size=4,
        ignore_warning=True)["text"],
    "chunks, stride 5 s, timestamps": lambda: asr(
        long.copy(), chunk_length_s=30, stride_length_s=5,
        return_timestamps=True, ignore_warning=True)["text"],
    "generate by hand": by_hand,
}
rows = []
for name, run in routes.items():
    t0 = time.perf_counter()
    hyp = run()
    rows.append({"route": name, "seconds": time.perf_counter() - t0,
                 "words": len(hyp.split()),
                 "WER": jiwer.wer(ref, norm(hyp))})
print("reference words:", len(ref.split()))
show.table(rows, floats=3)
