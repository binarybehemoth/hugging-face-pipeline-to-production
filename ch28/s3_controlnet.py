import torch
from diffusers import (ControlNetModel,
                       StableDiffusionControlNetPipeline)
from PIL import Image, ImageFilter

from ch28.common import lcm_pipeline, side_by_side
from lantern import data, hw, plots


def edge_map(image, blur=1, threshold=24):
    """White edges on black, in the manner of a Canny map."""
    gray = image.convert("L")
    gray = gray.filter(ImageFilter.GaussianBlur(blur))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = edges.point(lambda v: 255 * (v > threshold))
    return edges.convert("RGB")


tent = Image.open(data.photos()[0]["path"]).convert("RGB")  # P-01
edges = edge_map(tent)

device = hw.device()
hw.cap_gpu_memory()                  # raise instead of spilling
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/control_v11p_sd15_canny",
    variant="fp16", dtype=torch.bfloat16)
ctl = StableDiffusionControlNetPipeline.from_pipe(
    lcm_pipeline(), controlnet=controlnet, dtype=torch.bfloat16)
n = hw.count(controlnet)["params"] / 1e6
print(f"ControlNet: {n:.0f}M parameters, {type(ctl).__name__}")
prompt = "a red dome tent on snow in the mountains, photo"
negative = "drawing, sketch, lines, text, watermark, blurry"


def run(label, scale):
    generator = torch.Generator(device).manual_seed(5)
    try:
        with hw.peak() as p:
            out = ctl(prompt, image=edges,
                      negative_prompt=negative,
                      controlnet_conditioning_scale=scale,
                      num_inference_steps=6, guidance_scale=1.6,
                      generator=generator)
    except torch.OutOfMemoryError:
        print(f"{label:10} scale {scale}: out of memory")
        return None
    print(f"{label:10} scale {scale}: {p.seconds:5.1f} s,"
          f" peak GPU {p.gpu_mb:,.0f} MB")
    return out.images[0]


ctl.to(device)
run("as built", 1.0)
hw.free()
ctl.enable_attention_slicing()       # now the ControlNet as well
if device == "cuda":
    ctl.enable_model_cpu_offload()   # section 27.6.2
pictures = [edges] + [run("switched", s) for s in (1.0, 0.7)]
plots.save_image(side_by_side(pictures), 28, "controlnet")
