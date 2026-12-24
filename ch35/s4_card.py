from huggingface_hub import DatasetCard, DatasetCardData

import lantern
from lantern import data, show

repo = lantern.work("ch35/larch-tickets")          # s1 and s3
stats = data.stats()["tickets"]
splits = ", ".join(f"{name} {n:,}"
                   for name, n in stats["splits"].items())
labels = "\n".join(f"- `{name}`: {rule}."
                   for name, rule in data.LABEL_RULES.items())
body = f"""
# Larch & Lantern support tickets

{stats['count']:,} English messages to the support desk of an
imaginary outdoor-gear shop, each labeled with its main ask.
Synthetic: written by a seeded generator from a hand-made
grammar (package `lantern`); no customer, no real person.

## Splits
{splits}. Configuration `by_channel`: train by channel.

## Labels
{labels}

## Known issues
{stats['noisy_train']} train labels are wrong on purpose
(`noisy` is true); validation and test are clean.

## License
CC BY 4.0
"""

configs = DatasetCard.load(repo / "README.md").data.configs
card_data = DatasetCardData(
    license="cc-by-4.0", language=["en"],
    pretty_name="Larch & Lantern support tickets",
    task_categories=["text-classification"],
    size_categories=["1K<n<10K"], tags=["synthetic"],
    configs=configs)
card = DatasetCard(f"---\n{card_data.to_yaml()}\n---\n{body}")
card.save(repo / "README.md")
print(len(card.text.splitlines()), "lines of Markdown")
show.say("YAML keys: " + ", ".join(card.data.to_dict()))
print("validate():", card.validate())
