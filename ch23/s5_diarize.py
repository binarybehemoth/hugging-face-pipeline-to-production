import numpy as np
import soundfile as sf
import torch
from transformers import (AutoModelForAudioFrameClassification,
                          AutoProcessor)

from lantern import data

MODEL = "nvidia/Nemotron-3-Diarization"
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForAudioFrameClassification.from_pretrained(
    MODEL, dtype=torch.float32)
paths = [data.voice_notes()[i]["path"] for i in (0, 1, 10)]
waves = [sf.read(p, dtype="float32")[0] for p in paths]
gap = np.zeros(8000, dtype=np.float32)            # 0.5 s
call = np.concatenate([x for w in waves for x in (w, gap)])
inputs = processor(call, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
print("logits", tuple(logits.shape))     # 10 ms frames x 8 slots
mask = inputs["attention_mask"]
for s in processor.extract_speaker_dict(logits, mask)[0]:
    print(f"speaker {s['Speaker']}:", s["Start"], "to", s["End"])
