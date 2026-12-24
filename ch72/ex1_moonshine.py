"""Exercise 1: hear with Moonshine-tiny on the CPU (run without the GPU)."""
import statistics
import time

import jiwer
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import pipeline

from desk import Desk
from lantern import data


class MoonshineDesk(Desk):
    def hear(self, path):
        asr = self.get("asr", lambda: pipeline(
            "automatic-speech-recognition",
            model="moonshine-ai/moonshine-tiny", device="cpu",
            dtype=torch.float32))
        wave, rate = sf.read(path, dtype="float32")
        if rate != 16000:
            wave = resample_poly(wave, 16000, rate)
        out = asr({"raw": wave, "sampling_rate": 16000})
        return out["text"].strip()


for name, desk in (("whisper-tiny", Desk()),
                   ("moonshine-tiny", MoonshineDesk())):
    notes = data.voice_notes()
    heard, secs = [], []
    for n in notes:
        t = time.perf_counter()
        heard.append(desk.hear(n["path"]))
        secs.append(time.perf_counter() - t)
    wer = jiwer.wer([n["text"].lower() for n in notes],
                    [h.lower() for h in heard])
    print(f"{name}: WER {wer:.3f} lowercased; first {secs[0]:.1f} s,"
          f" median {statistics.median(secs[1:]):.2f} s a note")
    print("   V-01:", heard[0])
