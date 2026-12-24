import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from transformers import pipeline

from lantern import data, show

note = data.voice_notes()[4]          # V-05, synthetic speech
wave, rate = sf.read(note["path"], dtype="float32")
tel = resample_poly(wave, 1, 2).astype(np.float32)      # 8 kHz
back = resample_poly(tel, 2, 1).astype(np.float32)      # 16 kHz
asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny")
for name, x in (("original", wave), ("8k and back", back),
                ("8k as 16k", tel)):
    out = asr(x, generate_kwargs={"language": "en"})
    text = show.safe(out["text"]).strip()
    print(f"{name:12} {len(text.split()):3} words: {show.cut(text, 40)}")
