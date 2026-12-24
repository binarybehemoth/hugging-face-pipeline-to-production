import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig, ProgressCallback
from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset
from lantern import hw, show

hw.cap_gpu_memory()
chats = chat_dataset()["train"].select(range(48))


def three_steps(compute_dtype):
    hw.free()
    four_bit = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype)
    trainer = SFTTrainer(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        args=SFTConfig(output_dir=str(lantern.work("ch46/qlora")),
                       max_steps=3, per_device_train_batch_size=4,
                       learning_rate=2e-4, bf16=False,
                       report_to="none", save_strategy="no"),
        train_dataset=chats,
        quantization_config=four_bit,
        peft_config=LoraConfig(r=16, lora_alpha=32,
                               target_modules="all-linear",
                               task_type="CAUSAL_LM"))
    trainer.remove_callback(ProgressCallback)
    base = trainer.model.get_base_model()
    layer = base.model.layers[0].mlp.down_proj.base_layer
    print(type(trainer.model).__name__, "| a layer:",
          type(layer).__name__, "| lm_head:",
          base.lm_head.weight.dtype)
    with hw.peak() as p:
        trainer.train()
    return p


for dtype in (torch.float32, torch.bfloat16):
    try:
        print(f"compute {dtype}: OK,", three_steps(dtype))
    except RuntimeError as e:
        show.say(f"compute {dtype}: {type(e).__name__}: "
                 + str(e).splitlines()[0])
