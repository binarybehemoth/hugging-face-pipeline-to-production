import soundfile as sf
import torch
from transformers import pipeline

import lantern
from lantern import data

clf = pipeline("audio-classification",
               model="bookbot/distil-ast-audioset",
               device="cpu", dtype=torch.float32)
print("problem_type:", clf.model.config.problem_type)
clips = {"V-04 (synthetic)": data.voice_notes()[3]["path"],
         "LibriSpeech": lantern.work("ch23/libri0.wav")}
for name, path in clips.items():
    x = sf.read(path, dtype="float32")[0]
    for f in ("softmax", "sigmoid"):
        top = clf(x, top_k=2, function_to_apply=f)
        tops = ", ".join(f"{r['label']} {r['score']:.3f}"
                         for r in top)
        print(f"{name:17}{f:8}{tops}")
