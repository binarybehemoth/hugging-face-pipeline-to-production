import subprocess

from transformers import (AutoModelForImageTextToText,
                          AutoProcessor)

import lantern
from lantern import data, hw, show

clip = str(lantern.work("ch24/four-products.mp4"))
cmd = ["ffmpeg", "-y", "-loglevel", "error"]
for i in (3, 15, 0, 12):               # boots, lantern, tent, pot
    cmd += ["-loop", "1", "-t", "1", "-framerate", "25",
            "-i", str(data.photos()[i]["path"])]
cmd += ["-filter_complex", "concat=n=4,scale=256:256",
        "-c:v", "mpeg4", "-q:v", "3", clip]
subprocess.run(cmd, check=True)        # 4 s, one photo a second

model_id = "Qwen/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, device_map="auto")
question = "List the products shown in this video, in order."
msgs = [{"role": "user", "content": [
    {"type": "video", "path": clip},
    {"type": "text", "text": question}]}]
inputs = proc.apply_chat_template(
    msgs, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
    processor_kwargs={"cap_pixels_per_frame": True},
).to(model.device)
video_id = proc.tokenizer.convert_tokens_to_ids(proc.video_token)
n_video = int((inputs["input_ids"] == video_id).sum())
print("video tokens:", n_video,
      "grid (t, h, w):", inputs["video_grid_thw"][0].tolist())
n_prompt = inputs["input_ids"].shape[1]
with hw.peak() as p:
    ids = model.generate(**inputs, max_new_tokens=60,
                         do_sample=False)
print(p)
show.say(proc.batch_decode(ids[:, n_prompt:],
                           skip_special_tokens=True)[0].strip())
