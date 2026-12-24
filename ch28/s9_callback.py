import torch
from diffusers import AutoencoderTiny, DiffusionPipeline

from ch28.common import side_by_side
from lantern import hw, plots

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()
taesd = AutoencoderTiny.from_pretrained(
    "madebyollin/taesd", dtype=torch.bfloat16).to(device)
previews = []


def preview(pipe, step, timestep, tensors):
    if step in (0, 4, 9, 14):
        with torch.no_grad():
            x = taesd.decode(tensors["latents"]).sample
        previews.append(pipe.image_processor.postprocess(x)[0])
        print(f"step {step + 1:2} of {pipe.num_timesteps},"
              f" timestep {int(timestep)}")
    return tensors                  # unchanged: we only look


generator = torch.Generator(device).manual_seed(7)
out = pipe("a green dome camping tent on a plain light gray"
           " backdrop, product photo", num_inference_steps=20,
           generator=generator, callback_on_step_end=preview,
           callback_on_step_end_tensor_inputs=["latents"])
strip = side_by_side(previews + [out.images[0]], height=204)
plots.save_image(strip, 28, "denoising")
