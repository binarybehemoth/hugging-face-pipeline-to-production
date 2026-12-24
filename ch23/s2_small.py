import time

import soundfile as sf
import torch
from transformers import pipeline

from lantern import data

notes = data.voice_notes()                # 12 synthetic notes
audio = [sf.read(n["path"], dtype="float32")[0] for n in notes]
total = sum(len(a) for a in audio) / 16000
for model_id in ["openai/whisper-tiny",
                 "moonshine-ai/moonshine-tiny"]:
    asr = pipeline("automatic-speech-recognition", model=model_id,
                   device="cpu", dtype=torch.float32)
    t0 = time.perf_counter()
    out = [asr(a)["text"] for a in audio]          # 16 kHz arrays
    s = time.perf_counter() - t0
    print(f"{model_id:28} {total:.1f} s of audio in {s:.1f} s")
