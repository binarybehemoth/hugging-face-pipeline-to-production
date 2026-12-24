"""Chapter 39: the set-up shared by every variation."""
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, set_seed)

import lantern
from ch38.router import (LABELS, MODEL_ID, compute_metrics,
                         router_args, ticket_splits)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
splits = ticket_splits(tok, rows=500)    # 500 train, 400 valid.
parts = dict(train_dataset=splits["train"],
             eval_dataset=splits["validation"],
             processing_class=tok,
             compute_metrics=compute_metrics)


def new_model():
    """DistilBERT with a fresh eight-label head, seed 0."""
    set_seed(0)                       # before the head is drawn
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})


def args(name, **overrides):
    """Chapter 38's arguments, 2 epochs, batch 16, no saving."""
    settings = dict(epochs=2, batch_size=16, eval_strategy="no",
                    save_strategy="no",
                    load_best_model_at_end=False)
    settings.update(overrides)
    return router_args(lantern.work(f"ch39/{name}"), **settings)
