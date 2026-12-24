from transformers import AutoTokenizer

import lantern

text = ("My Kestrel 2 tent (order LL-48213) arrived with a "
        "torn zipper; can I return it?")
smol = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
lantern.show.tokens(smol, text)          # text -> pieces
ids = smol(text)["input_ids"]            # pieces -> numbers
print("ids:", ids[:8], "...")
print("decode(ids) == text:", smol.decode(ids) == text)

bert = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
lantern.show.tokens(bert, text)
ids = bert(text)["input_ids"]
print("ids:", ids[:6], "...", len(ids), "ids in all")
lantern.show.say(bert.decode(ids, skip_special_tokens=True))

t5 = AutoTokenizer.from_pretrained("google/flan-t5-small")
lantern.show.tokens(t5, text)
