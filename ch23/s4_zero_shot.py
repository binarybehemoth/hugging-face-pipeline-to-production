import torch
from transformers import pipeline

from lantern import data

clf = pipeline("zero-shot-audio-classification",
               model="laion/clap-htsat-fused",
               device="cpu", dtype=torch.float32)
labels = ["a person speaking", "music", "a telephone tone",
          "wind and rain"]
note = str(data.voice_notes()[3]["path"])        # 16 kHz WAV
r = clf(note, candidate_labels=labels)
for o in r:
    print(f"{o['score']:.2f}  {o['label']}")
