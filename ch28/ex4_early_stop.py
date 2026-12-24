import numpy as np
import torch
from diffusers import DiffusionPipeline

from ch28.common import side_by_side
from lantern import hw, work

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()
prompt = ("a green dome camping tent on a plain light gray"
          " backdrop, product photo")


def early_stop(threshold, min_step, log):
    state = {"prev": None}

    def callback(pipe, step, timestep, tensors):
        z = tensors["latents"].float()
        if state["prev"] is not None:
            change = (z - state["prev"]).abs().mean().item()
            log.append(change)
            if step + 1 >= min_step and change < threshold:
                pipe._interrupt = True       # skip the rest
                log.append(f"stopped after step {step + 1}")
        state["prev"] = z
        return tensors
    return callback


pictures = []
for threshold, min_step in [(0.0, 99), (0.03, 10), (0.05, 10),
                            (0.08, 10)]:
    log = []
    generator = torch.Generator(device).manual_seed(7)
    with hw.Timer() as t:
        image = pipe(prompt, num_inference_steps=20,
                     generator=generator,
                     callback_on_step_end=early_stop(threshold,
                                                     min_step, log)
                     ).images[0]
    pictures.append(image)
    if threshold == 0.0:
        print("mean change per step (every 4th):",
              " ".join(f"{c:.3f}" for c in log[::4]))
    stop = next((x for x in log if isinstance(x, str)), "all 21")
    diff = np.abs(np.asarray(image, float)
                  - np.asarray(pictures[0], float)).mean()
    print(f"threshold {threshold}, from step {min_step}: {stop},"
          f" {t.seconds:.0f} s, {diff:.1f} levels from the full run")
side_by_side(pictures).save(work("ch28/ex4_early_stop.png"))
