from transformers import pipeline

import lantern
from lantern import show

asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny")
print(asr.type, asr.device, asr.model.dtype)
path = str(lantern.work("ch23/libri0.wav"))     # written by s1
show.say(asr(path)["text"])

r = asr(path, return_timestamps=True)
print("segments:", [c["timestamp"] for c in r["chunks"]])
r = asr(path, return_timestamps="word")
words = [f'{c["text"].strip()} {c["timestamp"]}'
         for c in r["chunks"]]
print(len(words), "words:", " | ".join(words[:3]))
r = asr(path, generate_kwargs={"language": "french"})
fr = r["text"].split()
print(len(fr), "words for 17 spoken;", fr.count("de"), "are 'de'")
