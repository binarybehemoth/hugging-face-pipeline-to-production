import datasets
from datasets import Audio, load_dataset

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

minds = load_dataset("PolyAI/minds14", "en-US", split="train")
up = minds.cast_column("audio", Audio(sampling_rate=16000))
for name, d in (("stored", minds), ("cast", up)):
    s = d[0]["audio"].get_all_samples()
    print(f"{name:6} {d.features['audio'].sampling_rate:>5} Hz",
          tuple(s.data.shape), f"{s.duration_seconds:.2f} s")
print("same Arrow files:", up.cache_files == minds.cache_files)
with lantern.hw.Timer() as t:
    n = sum(r["audio"].get_all_samples().data.shape[-1]
            for r in up)
minutes = n / 16000 / 60
print(f"all {len(up)}: {minutes:.1f} min in {t.seconds:.1f} s")
