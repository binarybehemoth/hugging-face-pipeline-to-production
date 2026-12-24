import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import (AutoProcessor,
                          WhisperForConditionalGeneration)
from transformers.models.whisper.english_normalizer import (
    EnglishTextNormalizer)

import lantern
from lantern import data

MODEL = "openai/whisper-tiny"
processor = AutoProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.float32)
rng, rate = np.random.default_rng(0), 16000
clips = {"silence": np.zeros(10 * rate),                 # 10 s
         "white noise": rng.normal(0, 0.05, 10 * rate)}
speech = sf.read(lantern.work("ch23/libri0.wav"))[0]   # 5.86 s
rms = np.sqrt(np.mean(speech ** 2))
for db in (10, 5, 0):                  # signal-to-noise ratio
    noise = rng.normal(0, rms / 10 ** (db / 20), len(speech))
    clips[f"speech {db} dB"] = speech + noise
for name, x in clips.items():
    inputs = processor(x.astype(np.float32), sampling_rate=rate,
                       return_tensors="pt")
    out = model.generate(**inputs, language="english",
                         return_dict_in_generate=True,
                         output_scores=True)
    lp = model.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True)
    text = processor.batch_decode(out.sequences,
                                  skip_special_tokens=True)[0]
    print(f"{name:12}{lp.mean():6.2f}  {text.strip()[:44]}")

norm = EnglishTextNormalizer(
    processor.tokenizer.english_spelling_normalizer)
brands = sorted({p["name"].split()[0] for p in data.products()})
prompt = processor.get_prompt_ids(", ".join(brands) + ".",
                                  return_tensors="pt")
refs, plain, primed = [], [], []
for note in data.voice_notes():
    x = sf.read(note["path"], dtype="float32")[0]
    inputs = processor(x, sampling_rate=rate, return_tensors="pt")
    for hyps, extra in ((plain, {}),
                        (primed, {"prompt_ids": prompt})):
        ids = model.generate(**inputs, language="english",
                             **extra)
        hyps.append(processor.batch_decode(
            ids, skip_special_tokens=True)[0].strip())
    refs.append(note["text"])
print(len(brands), "brands,", prompt.shape[-1], "prompt tokens")
for label, hyps in (("without", plain), ("with", primed)):
    w = jiwer.wer([norm(r) for r in refs],
                  [norm(h) for h in hyps])
    print(f"{label:8} WER {w:.3f}  V-01: {hyps[0][:36]}")
