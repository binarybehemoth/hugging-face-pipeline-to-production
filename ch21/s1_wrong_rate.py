import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from transformers import pipeline

import lantern
from lantern import data, show

note = data.voice_notes()[4]          # V-05, synthetic speech
wave, rate = sf.read(note["path"], dtype="float32")
phone = resample_poly(wave, 441, 160).astype(np.float32)
sf.write(lantern.work("ch21/v05-44k.wav"), phone, 44100)
print(note["id"], rate, len(wave), "->", 44100, len(phone))

asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny")
for name, x in (("16 kHz", wave), ("44.1 kHz", phone)):
    out = asr(x, generate_kwargs={"language": "en"})
    text = show.safe(out["text"]).strip()
    words = len(text.split())
    print(f"{name:8} {words:3} words: {show.cut(text, 38)}")
