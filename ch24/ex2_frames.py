"""Answer to exercise 2: s6_video.py with num_frames=4 and fps=None (run after s6_video.py made the clip)."""
from transformers import AutoModelForImageTextToText, AutoProcessor

import lantern
from lantern import hw, show

clip = str(lantern.work("ch24/four-products.mp4"))
model_id = "Qwen/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto")
question = "List the products shown in this video, in order."
msgs = [{"role": "user", "content": [
    {"type": "video", "path": clip},
    {"type": "text", "text": question}]}]
for kwargs in ({"cap_pixels_per_frame": True, "num_frames": 4, "fps": None},
               {"cap_pixels_per_frame": True, "num_frames": 8, "fps": None}):
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        processor_kwargs=dict(kwargs)).to(model.device)
    video_id = proc.tokenizer.convert_tokens_to_ids(proc.video_token)
    n_video = int((inputs["input_ids"] == video_id).sum())
    print("num_frames", kwargs["num_frames"], "| video tokens:", n_video,
          "| grid (t, h, w):", inputs["video_grid_thw"][0].tolist())
    n_prompt = inputs["input_ids"].shape[1]
    with hw.peak() as p:
        ids = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    print(" ", p)
    show.say(proc.batch_decode(ids[:, n_prompt:], skip_special_tokens=True)[0].strip(), indent="  ")
