import csv
import shutil

import datasets
from datasets import load_dataset

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

root = lantern.work("ch34/voice")
shutil.rmtree(root, ignore_errors=True)
root.mkdir(parents=True)
with open(root / "metadata.csv", "w", newline="") as f:
    meta = csv.writer(f)
    meta.writerow(["file_name", "text", "intent"])
    for v in data.voice_notes():       # 12 synthetic voice notes
        shutil.copy(v["path"], root / v["file"])
        meta.writerow([v["file"], v["text"], v["label"]])

notes = load_dataset("audiofolder", data_dir=str(root))["train"]
print(notes.column_names, notes[0]["intent"])
dec = notes[0]["audio"]
m = dec.metadata
print(type(dec).__name__, m.sample_rate, m.num_channels, m.codec,
      f"{m.duration_seconds:.2f} s")
part = dec.get_samples_played_in_range(1.0, 2.5)
print("1.0 to 2.5 s:", tuple(part.data.shape))
print("['array']", dec["array"].shape, dec["array"].dtype)
