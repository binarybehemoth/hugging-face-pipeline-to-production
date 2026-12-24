import soundfile as sf
from transformers import WhisperFeatureExtractor
from transformers.audio_utils import load_audio

import lantern

wav = str(lantern.work("ch21/v05-44k.wav"))   # made by s1
x, rate = sf.read(wav, dtype="float32")
fe = WhisperFeatureExtractor.from_pretrained(
    "openai/whisper-tiny")
wrong = fe(x, return_attention_mask=True, return_tensors="pt")
right = fe(load_audio(wav, sampling_rate=16000),
           sampling_rate=16000, return_attention_mask=True,
           return_tensors="pt")
for name, f in (("44.1 kHz, no rate", wrong), ("16 kHz", right)):
    frames = int(f["attention_mask"].sum())
    print(f"{name:18} {frames:5} frames = {frames / 100:.2f} s")
