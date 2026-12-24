from huggingface_hub import ModelCard, ModelCardData

import lantern
from lantern import data

TEMPLATE = """---
{{ card_data }}
---
# Ticket router
Routes an English support message of Larch & Lantern to one
of eight intents. Not for other shops, languages or refunds.
Training data: {{ n_train }} generated tickets, 40 mislabeled.

## Accuracy on the {{ n_test }} test tickets
{% for name, acc in results -%}
- {{ name }}: {{ "%.3f" | format(acc) }}
{% endfor %}"""

stats = data.stats()["tickets"]
results = [("this model", 0.922),            # Chapter 5
           ("TF-IDF + logistic regression",
            stats["baselines"]["tfidf_logreg"]["accuracy"])]
card_data = ModelCardData(
    license="apache-2.0", library_name="transformers",
    pipeline_tag="text-classification", language="en",
    base_model="distilbert/distilbert-base-uncased",
    tags=["support-tickets"])
card = ModelCard.from_template(
    card_data, template_str=TEMPLATE, results=results,
    n_train=stats["splits"]["train"],
    n_test=stats["splits"]["test"])
path = lantern.work("ch11/ticket-router/README.md")
card.save(path)
print(card.data.to_yaml())
