"""Chapter 43: the data, the model and the score of every loop."""
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, DataCollatorWithPadding,
                          set_seed)

from ch38.router import (LABELS, MODEL_ID, compute_metrics,
                         ticket_splits)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
splits = ticket_splits(tok)             # 2,000 / 400 / 600 rows
collate = DataCollatorWithPadding(tok)  # pads; label -> labels


def loaders(batch_size=32):
    """Shuffled training batches (seed 0) and the test batches."""
    g = torch.Generator().manual_seed(0)
    train = DataLoader(splits["train"], batch_size=batch_size,
                       shuffle=True, collate_fn=collate,
                       generator=g)
    test = DataLoader(splits["test"], batch_size=64,
                      collate_fn=collate)
    return train, test


def new_model():
    """DistilBERT with a fresh eight-label head, seed 0."""
    set_seed(0)                    # before the head is drawn
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})


def score(logits, labels):
    """Chapter 38's metrics from lists of logits and label ids."""
    return compute_metrics((torch.cat(logits).float().numpy(),
                            torch.cat(labels).numpy()))
