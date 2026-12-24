import time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoProcessor, pipeline
from transformers import GradiumPhononTTSForConditionalGeneration

import lantern
from lantern import show

MODEL = "gradium/phonon-31m-en"
processor = AutoProcessor.from_pretrained(MODEL)
model = GradiumPhononTTSForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.float32)
file = hf_hub_download(MODEL, "default-voice.safetensors")
voice = load_file(file)["speaker_wavs"][0].T.float()  # (125, 512)


def speak(text, name, seed=0):
    conv = [{"role": "user", "content": [
        {"type": "audio"}, {"type": "text", "text": text}]}]
    inputs = processor.apply_chat_template(
        conv, tokenize=True, return_dict=True,
        add_generation_prompt=True,
        processor_kwargs={"audio_prompt_latents": [voice]})
    torch.manual_seed(seed)                     # it samples
    t0 = time.perf_counter()
    out = model.generate(**inputs)
    wave = processor.decode(out.audio_latents,
                            out.audio_latents_mask)[0]
    s = time.perf_counter() - t0
    path = lantern.work(f"ch23/{name}.wav")
    processor.save_audio(wave, path)
    sec = len(wave) / processor.feature_extractor.sampling_rate
    print(f"{name}: latents {tuple(out.audio_latents.shape)},"
          f" {sec:.2f} s of audio in {s:.2f} s")
    return path


asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny",
               device="cpu", dtype=torch.float32)
texts = {"digits": "Order LL-48225 has not moved since 11/19."
                   " Where is my parcel?",
         "words": "Order L L four eight two two five has not"
                  " moved since November nineteenth."
                  " Where is my parcel?"}
for name, text in texts.items():
    path = speak(text, f"order-note-{name}")
    show.say("  heard: " + asr(str(path))["text"].strip())
