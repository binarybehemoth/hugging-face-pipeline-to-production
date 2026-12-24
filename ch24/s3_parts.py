from transformers import AutoProcessor

from lantern import data, show

msgs = [{"role": "user", "content": [
    {"type": "image", "path": str(data.photos()[3]["path"])},
    {"type": "audio", "path": str(data.voice_notes()[0]["path"])},
    {"type": "text", "text": "Does the customer mean these?"}]}]
for model_id in ("HuggingFaceTB/SmolVLM-256M-Instruct",
                 "Qwen/Qwen3.5-0.8B"):
    proc = AutoProcessor.from_pretrained(model_id)
    try:
        text = proc.apply_chat_template(
            msgs, add_generation_prompt=True)
        show.say(repr(text))
    except Exception as e:
        print(type(e).__name__, e)
