import jiwer
from transformers.models.whisper.english_normalizer import (
    EnglishTextNormalizer)

ref = "I'd like to return the Ridge 2 tent."      # what was said
hyp = "i would like to return the ridge two tent"  # transcript
o = jiwer.process_words(ref, hyp)
print(f"raw WER {o.wer:.3f} (S {o.substitutions},"
      f" D {o.deletions}, I {o.insertions}, hits {o.hits}),"
      f" CER {jiwer.cer(ref, hyp):.3f}")
norm = EnglishTextNormalizer({})        # Whisper's English rules
print("normalized: WER", jiwer.wer(norm(ref), norm(hyp)),
      "for", repr(norm(hyp)))
