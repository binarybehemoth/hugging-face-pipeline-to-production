import time

import torch
from transformers import StoppingCriteria

from lantern import hw


class Clock(StoppingCriteria):
    """Records when each new token arrives; never stops."""

    def __init__(self):
        self.times = []

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.is_cuda:
            torch.cuda.synchronize()          # wait for the GPU
        self.times.append(time.perf_counter())
        return torch.zeros(input_ids.shape[0], dtype=torch.bool,
                           device=input_ids.device)


def measure(model, tok, messages, max_new_tokens=64, **gen):
    """First-token time, decoding speed and peak memory."""
    enc = tok.apply_chat_template(messages, return_tensors="pt",
                                  add_generation_prompt=True)
    enc, n = enc.to(model.device), max_new_tokens
    model.generate(**enc, max_new_tokens=2, **gen)     # warm-up
    clock = Clock()
    with hw.peak() as p:              # synchronizes, resets peak
        t0 = time.perf_counter()
        model.generate(**enc, max_new_tokens=n, min_new_tokens=n,
                       do_sample=False, stopping_criteria=[clock],
                       **gen)
    t = clock.times
    return {"prompt_tokens": enc["input_ids"].shape[1],
            "first_token_ms": round((t[0] - t0) * 1000),
            "tokens_per_s": round((n - 1) / (t[-1] - t[0]), 1),
            "peak_mb": round(p.gpu_mb)}
