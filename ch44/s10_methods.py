import warnings

import torch
from peft import (IA3Config, LNTuningConfig, LoHaConfig,
                  LoKrConfig, LoraConfig, PeftType,
                  PrefixTuningConfig, PromptEncoderConfig,
                  PromptTuningConfig, VeraConfig, get_peft_model)
from transformers import AutoModelForCausalLM

from lantern import show

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
qv = {"target_modules": ["q_proj", "v_proj"]}
soft = {"num_virtual_tokens": 20}
methods = [("LoRA r=8", LoraConfig, qv),
           ("DoRA r=8", LoraConfig, {**qv, "use_dora": True}),
           ("LoHa r=8", LoHaConfig, qv),
           ("LoKr r=8", LoKrConfig, qv),
           ("VeRA r=256", VeraConfig, {**qv, "r": 256}),
           ("IA3", IA3Config, {}),
           ("LayerNorm tuning", LNTuningConfig, {}),
           ("prompt tuning", PromptTuningConfig, soft),
           ("prefix tuning", PrefixTuningConfig, soft),
           ("P-tuning", PromptEncoderConfig,
            {**soft, "encoder_hidden_size": 128})]
rows = []
for label, config_class, options in methods:
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32)
    config = config_class(task_type="CAUSAL_LM", **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = get_peft_model(model, config)
    trainable, total = peft_model.get_nb_trainable_parameters()
    rows.append([label, config_class.__name__, f"{trainable:,}",
                 f"{trainable / total:.3%}", len(caught)])
show.table(rows, align="llrrr", headers=["method", "config class",
                                         "trainable", "share",
                                         "warnings"])
print(len(PeftType), "members in PeftType")
