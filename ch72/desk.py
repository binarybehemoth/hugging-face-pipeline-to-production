"""Chapter 72: a help desk for voice notes and product photos.

Desk(resident=True) runs five steps over six models: hear(path),
route(text), answer(text), look(image), speak(text, path).
Desk(resident=False) keeps at most one model on the device.
speakable(reply) prepares a reply for speech.
"""
import gc
import re

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.signal import resample_poly
from transformers import (AutoModelForCausalLM,
                          AutoModelForImageTextToText,
                          AutoProcessor, AutoTokenizer, pipeline)
from transformers import (
    GradiumPhononTTSForConditionalGeneration as Phonon)

from ch38.router import ensure_router
from ch46.assistant import ensure_assistant, generate_reply
from lantern import data

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = "auto" if DEV == "cuda" else torch.float32
CATS = sorted({p["category"] for p in data.photos()})


class Desk:
    """Six models behind five steps, resident or one at a time."""

    def __init__(self, resident=True):
        self.resident, self.models = resident, {}

    def get(self, name, load):
        """The model called name, built by load() at first use."""
        if name not in self.models:
            if not self.resident:          # free the one before
                self.models.clear()
                gc.collect()
                torch.cuda.empty_cache()
            self.models[name] = load()
        return self.models[name]

    def hear(self, path):
        """Speech to text (Whisper-tiny); WAV needs no FFmpeg."""
        asr = self.get("asr", lambda: pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-tiny", device=DEV, dtype=DTYPE))
        wave, rate = sf.read(path, dtype="float32")
        if rate != 16000:              # a browser records 48 kHz
            wave = resample_poly(wave, 16000, rate)
        out = asr({"raw": wave, "sampling_rate": 16000},
                  generate_kwargs={"language": "en",
                                   "task": "transcribe"})
        return out["text"].strip()

    def route(self, text):
        """Chapter 38's ticket router: (intent, probability)."""
        router = self.get("router", lambda: pipeline(
            "text-classification", model=str(ensure_router()),
            device=DEV))
        top = router(text)[0]
        return top["label"], top["score"]

    def answer(self, text):
        """Chapter 46's assistant: a greedy house-style reply."""
        model, tok = self.get("lm", lambda: (
            AutoModelForCausalLM.from_pretrained(
                ensure_assistant(), device_map=DEV, dtype=DTYPE),
            AutoTokenizer.from_pretrained(ensure_assistant())))
        return generate_reply(model, tok, text, max_new_tokens=80)

    def look(self, image, split=False):
        """Photo to (category, probability, description)."""
        clip = self.get("clip", lambda: pipeline(
            "zero-shot-image-classification",
            model="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
            device=DEV, dtype=DTYPE))
        top = clip(image, candidate_labels=CATS,
                   hypothesis_template="a product photo of {}")[0]
        del clip                         # so that it can be freed
        model, proc = self.get("vlm", lambda: (
            AutoModelForImageTextToText.from_pretrained(
                "HuggingFaceTB/SmolVLM-256M-Instruct",
                device_map=DEV, dtype=DTYPE),
            AutoProcessor.from_pretrained(
                "HuggingFaceTB/SmolVLM-256M-Instruct")))
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text",
             "text": "Describe this product in one sentence."}]}]
        enc = proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            processor_kwargs={"do_image_splitting": split},
        ).to(model.device)
        ids = model.generate(**enc, max_new_tokens=40,
                             do_sample=False)
        new = ids[:, enc["input_ids"].shape[1]:]
        text = proc.batch_decode(new, skip_special_tokens=True)[0]
        return top["label"], top["score"], text.strip()

    def speak(self, text, path):
        """Text to speech (phonon); returns seconds of audio."""
        model, proc, voice = self.get("tts", lambda: (
            Phonon.from_pretrained("gradium/phonon-31m-en",
                                   device_map=DEV, dtype=DTYPE),
            AutoProcessor.from_pretrained(
                "gradium/phonon-31m-en"),
            load_file(hf_hub_download(
                "gradium/phonon-31m-en",
                "default-voice.safetensors"))))
        conv = [{"role": "user", "content": [
            {"type": "audio"}, {"type": "text", "text": text}]}]
        inputs = proc.apply_chat_template(
            conv, tokenize=True, return_dict=True,
            add_generation_prompt=True, processor_kwargs={
                "audio_prompt_latents": [
                    voice["speaker_wavs"][0].T.float()]},
        ).to(model.device)
        torch.manual_seed(0)               # phonon samples
        with torch.no_grad():
            out = model.generate(**inputs)
        wave = proc.decode(out.audio_latents,
                           out.audio_latents_mask)[0]
        proc.save_audio(wave, path)        # 24 kHz WAV
        return len(wave) / proc.feature_extractor.sampling_rate


def speakable(reply):
    """The words to read aloud: no source tag, and amounts and
    order ids written the way a voice should say them."""
    lines = [line for line in reply.splitlines()
             if not re.fullmatch(r"\[[\w-]+\]", line.strip())]
    text = " ".join(lines)
    text = re.sub(r"USD (\d+)\.00\b", r"\1 dollars", text)
    text = re.sub(r"USD (\d+)\.(\d\d)", r"\1 dollars \2", text)
    return re.sub(r"\bLL-(\d{5})\b",
                  lambda m: "L L " + " ".join(m.group(1)), text)
