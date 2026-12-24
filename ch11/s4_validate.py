from huggingface_hub import ModelCard

import lantern
from lantern import show

path = lantern.work("ch11/ticket-router/README.md")
card = ModelCard.load(path)
print("the card of s4_card.py:", card.validate())
broken = {"license": "Apache 2.0",
          "base_model": "your-name/no-such-model"}
for key, value in broken.items():
    bad = ModelCard(card.content)
    bad.data[key] = value
    try:
        bad.validate()
        print(f"{key}={value!r}: accepted")
    except ValueError as e:
        print(f"{key}={value!r}:", show.cut(str(e)[9:], 42))
