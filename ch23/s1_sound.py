import soundfile as sf
from datasets import load_dataset

import lantern

ds = load_dataset("hf-internal-testing/librispeech_asr_dummy",
                  "clean", split="validation")
s = ds[0]["audio"].get_all_samples()  # from an AudioDecoder
print(s.sample_rate, tuple(s.data.shape), s.data.dtype)
wave = s.data[0].numpy()                # channel 0 as NumPy
path = lantern.work("ch23/libri0.wav")
sf.write(path, wave, s.sample_rate, subtype="PCM_16")
i = sf.info(path)
print(path.name, i.samplerate, i.channels, i.subtype, i.duration)
print(wave[:4].round(4), f"peak {abs(wave).max():.2f}")
