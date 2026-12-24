"""Figure of 23.1: waveform and Whisper log-mel features of voice note V-05
(synthetic speech made with gradium/phonon-31m-en), saved as
images/charts/ch23-voice-note-spectrogram.png."""
import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor

from lantern import data, plots

note = data.voice_notes()[4]                       # V-05, 5.12 s
x, sr = sf.read(note["path"], dtype="float32")
fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny")
mel = fe(x, sampling_rate=sr, return_tensors="np")["input_features"][0]
n = len(x) // fe.hop_length                        # frames that hold sound
print(note["id"], mel.shape, "frames with sound:", n)

fig, ax = plots.fig(height=2.0)
fig.clear()
top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1, 2])
t = np.arange(len(x)) / sr
top.plot(t, x, color="black", linewidth=0.25, linestyle="-", marker="")
top.set_ylabel("amplitude")
top.set_ylim(-0.6, 0.6)
top.grid(False)
bottom.imshow(mel[:, :n], origin="lower", aspect="auto", cmap="gray_r",
              extent=[0, n * fe.hop_length / sr, 0, mel.shape[0]])
bottom.grid(False)
bottom.set_ylabel("mel band (0-79)")
bottom.set_xlabel("time (s)")
bottom.set_xlim(0, len(x) / sr)
plots.save(fig, 23, "voice-note-spectrogram")
