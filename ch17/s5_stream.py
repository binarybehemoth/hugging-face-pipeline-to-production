import asyncio
import time
from threading import Thread

import torch
from transformers import (AsyncTextIteratorStreamer,
                          AutoModelForCausalLM, AutoTokenizer,
                          TextIteratorStreamer, TextStreamer)

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user",
         "content": "Give two tips for drying a wet tent."}]
args = dict(**tok.apply_chat_template(msgs, return_tensors="pt",
                                      add_generation_prompt=True),
            do_sample=False)
printer = TextStreamer(tok, skip_prompt=True,
                       skip_special_tokens=True)
model.generate(**args, max_new_tokens=12, streamer=printer)

streamer = TextIteratorStreamer(tok, skip_prompt=True, timeout=60,
                                skip_special_tokens=True)
job = Thread(target=model.generate, kwargs=dict(
    **args, max_new_tokens=40, streamer=streamer))
start, pieces = time.perf_counter(), []
job.start()
for piece in streamer:              # waits for the next piece
    if not pieces:
        first = time.perf_counter() - start
    pieces.append(piece)
job.join()
total = time.perf_counter() - start
print(f"{len(pieces)} pieces, first after {first:.2f} s,"
      f" all after {total:.2f} s")
show.say(repr(pieces[:12]))

async def collect():                # as a web server would
    queue = AsyncTextIteratorStreamer(tok, skip_prompt=True,
                                      skip_special_tokens=True)
    Thread(target=model.generate, kwargs=dict(
        **args, max_new_tokens=40, streamer=queue)).start()
    return [piece async for piece in queue]

print("async, same text:", "".join(asyncio.run(collect())) ==
      "".join(pieces))
