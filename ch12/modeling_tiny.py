import torch
from transformers import PreTrainedConfig, PreTrainedModel

print("modeling_tiny.py is running, with your rights")


class TinyConfig(PreTrainedConfig):
    model_type = "tiny-custom"


class TinyModel(PreTrainedModel):
    config_class = TinyConfig

    def __init__(self, config):
        super().__init__(config)
        self.proj = torch.nn.Linear(4, 4)
        self.post_init()
