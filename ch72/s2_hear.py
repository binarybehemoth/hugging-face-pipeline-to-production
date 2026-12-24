import statistics
import time
from difflib import SequenceMatcher

import jiwer
from transformers.models.whisper.english_normalizer import (
    EnglishTextNormalizer)

import lantern
from desk import Desk
from lantern import data, show

desk = Desk()
notes = data.voice_notes()        # 12 notes, synthetic speech
heard, secs = [], []
for n in notes:
    t = time.perf_counter()
    heard.append(desk.hear(n["path"]))
    secs.append(time.perf_counter() - t)
asr = desk.models["asr"]
print("whisper-tiny on", asr.device, asr.model.dtype)
norm = EnglishTextNormalizer(
    asr.tokenizer.english_spelling_normalizer)
low = jiwer.wer([n["text"].lower() for n in notes],
                [h.lower() for h in heard])
said = [norm(n["text"]).split() for n in notes]
got = [norm(h).split() for h in heard]
normed = jiwer.wer([" ".join(w) for w in said],
                   [" ".join(w) for w in got])
audio = sum(n["seconds"] for n in notes)
print(f"WER {low:.3f} lowercased, {normed:.3f} normalized"
      f" ({len(notes)} notes, {audio:.1f} s of audio)")
print(f"first note {secs[0]:.1f} s (loading), then median"
      f" {statistics.median(secs[1:]):.2f} s a note")
for n, a, b in zip(notes, said, got):
    ops = SequenceMatcher(None, a, b).get_opcodes()
    diff = [f"{' '.join(a[i:j])} -> {' '.join(b[k:m])}"
            for tag, i, j, k, m in ops if tag != "equal"]
    if diff:
        print(n["id"], "; ".join(diff))
other = lantern.work("ch23/order-note-words.wav")   # 24 kHz
show.say("24 kHz file: " + show.safe(desk.hear(other)))
