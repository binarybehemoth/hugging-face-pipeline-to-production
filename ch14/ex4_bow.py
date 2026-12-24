from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class BowConfig(PreTrainedConfig):
    model_type = "lantern-bow"

    def __init__(self, vocab_size=30522, hidden_size=64,
                 dropout=0.1, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        super().__init__(**kwargs)


class BowForSequenceClassification(PreTrainedModel):
    config_class = BowConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.bag = nn.EmbeddingBag(c.vocab_size, c.hidden_size,
                                   padding_idx=0)
        self.drop = nn.Dropout(c.dropout)
        self.head = nn.Linear(c.hidden_size, c.num_labels)
        self.post_init()

    def forward(self, input_ids, **kwargs):
        logits = self.head(self.drop(self.bag(input_ids)))
        return SequenceClassifierOutput(logits=logits)
