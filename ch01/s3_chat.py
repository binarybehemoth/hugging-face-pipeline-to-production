import torch
from transformers import pipeline

from lantern import show

chat = pipeline("text-generation",
                model="HuggingFaceTB/SmolLM2-135M-Instruct",
                dtype=torch.float32)
print(chat.device, chat.model.dtype)
messages = [{"role": "user",
             "content": "Why does a wet down jacket stop keeping "
                        "you warm? Answer in two sentences."}]
out = chat(messages, max_new_tokens=60, do_sample=False)
show.say(show.safe(out[0]["generated_text"][-1]["content"]))
