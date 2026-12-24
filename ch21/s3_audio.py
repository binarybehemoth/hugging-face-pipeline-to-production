import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor
from transformers.audio_utils import load_audio

import lantern
from lantern import show

wav = str(lantern.work("ch21/v05-44k.wav"))   # made by s1
x, rate = sf.read(wav, dtype="float32")
fe = WhisperFeatureExtractor.from_pretrained(
    "openai/whisper-tiny")
try:
    fe(x, sampling_rate=rate)
except ValueError as e:
    show.say(f"{type(e).__name__}: {str(e).split('. ')[1]}")
ref = load_audio(wav, sampling_rate=16000)
print(rate, len(x), "->", 16000, len(ref), ref.dtype)

f = fe(ref, sampling_rate=16000, return_attention_mask=True,
       return_tensors="pt")
print("5.1 s ", tuple(f["input_features"].shape),
      "mask sum", int(f["attention_mask"].sum()))
long = np.tile(ref, 9)                            # 46.1 s
cut = fe(long, sampling_rate=16000, return_tensors="pt")
full = fe(long, sampling_rate=16000, truncation=False,
          padding="longest", return_tensors="pt")
print("46.1 s", tuple(cut["input_features"].shape), "or",
      tuple(full["input_features"].shape))
two = fe(np.stack([ref, ref]), sampling_rate=16000,
         return_tensors="pt")
print("stereo", tuple(two["input_features"].shape))
i16 = (ref * 32767).astype(np.int16)
d = fe(i16, sampling_rate=16000, return_tensors="pt")
diff = (d["input_features"] - f["input_features"]).abs().max()
print(f"int16  largest difference {diff:.2f}")
