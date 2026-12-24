from transformers import pipeline

from lantern import show

chat = pipeline("text-generation",
                model="HuggingFaceTB/SmolLM2-360M-Instruct")
print(chat.device, chat.model.dtype)
messages = [
    {"role": "system",
     "content": "You are Lantern, the assistant of Larch &"
                " Lantern, an outdoor-gear shop. Answer in one"
                " or two sentences."},
    {"role": "user",
     "content": "Is a 3-season tent enough for a summer trip in"
                " the mountains?"}]
out = chat(messages, max_new_tokens=60, do_sample=False)
history = out[0]["generated_text"]
print([m["role"] for m in history])
show.say(show.safe(history[-1]["content"]))
