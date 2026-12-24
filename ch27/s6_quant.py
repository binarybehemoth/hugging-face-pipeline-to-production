import torch
from diffusers import PipelineQuantizationConfig

from lantern import show

nf4 = PipelineQuantizationConfig(
    quant_backend="bitsandbytes_4bit",
    quant_kwargs={"load_in_4bit": True,
                  "bnb_4bit_quant_type": "nf4",
                  "bnb_4bit_compute_dtype": torch.bfloat16},
    components_to_quantize=["unet", "text_encoder"])
print(nf4.quant_backend, nf4.components_to_quantize)
try:
    PipelineQuantizationConfig(quant_backend="int3",
                               quant_kwargs={"bits": 3})
except ValueError as e:
    show.say(str(e).splitlines()[-1])
