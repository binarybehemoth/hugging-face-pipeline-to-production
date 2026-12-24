import datasets
from datasets import load_dataset

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

minds = load_dataset("PolyAI/minds14", "en-US", split="train")
with lantern.hw.Timer() as t:
    lengths = [(r["audio"].metadata.duration_seconds, i)
               for i, r in enumerate(minds)]   # headers only
for seconds, i in sorted(lengths, reverse=True)[:5]:
    intent = minds.features["intent_class"].int2str(
        minds[i]["intent_class"])
    print(f"row {i:3}  {seconds:5.1f} s  {intent}")
print(f"{len(lengths)} headers read in {t.seconds:.1f} s")
