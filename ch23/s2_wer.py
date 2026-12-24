import jiwer
import soundfile as sf
from datasets import load_dataset
from transformers import pipeline
from transformers.models.whisper.english_normalizer import (
    EnglishTextNormalizer)

from lantern import data, show

ds = load_dataset("hf-internal-testing/librispeech_asr_dummy",
                  "clean", split="validation")
asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny")
norm = EnglishTextNormalizer(
    asr.tokenizer.english_spelling_normalizer)
print(norm("Mr. Quilter's 2 books cost $20, colour and all."))
refs = ds["text"]
hyps = [o["text"] for o in asr(list(ds["audio"]), batch_size=8)]
low = jiwer.wer([r.lower() for r in refs],
                [h.lower() for h in hyps])
m = jiwer.process_words([norm(r) for r in refs],
                        [norm(h) for h in hyps])
print(f"{len(refs)} utterances: WER {low:.3f} lowercased,"
      f" {m.wer:.3f} normalized")
print(f"hits {m.hits}, substitutions {m.substitutions},"
      f" deletions {m.deletions}, insertions {m.insertions}")


def wer(truth, out, f):
    return jiwer.wer([f(t) for t in truth], [f(o) for o in out])


notes = data.voice_notes()
sets = {"LibriSpeech (real, 73)": (list(ds["audio"]), refs),
        "voice notes (synthetic, 12)":
            ([sf.read(n["path"], dtype="float32")[0]
              for n in notes], [n["text"] for n in notes])}
rows = []
for model_id in ["openai/whisper-tiny",
                 "moonshine-ai/moonshine-tiny"]:
    asr = pipeline("automatic-speech-recognition", model=model_id)
    for name, (audio, truth) in sets.items():
        out = [o["text"] for o in asr(audio)]     # one at a time
        rows.append({"model": model_id.split("/")[1], "data": name,
                     "lower": wer(truth, out, str.lower),
                     "normalized": wer(truth, out, norm)})
show.table(rows)
