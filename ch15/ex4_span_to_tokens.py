from transformers import AutoTokenizer

import lantern

tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")


def span_to_tokens(enc, start, end):
    """First and last token of characters start..end-1."""
    first = enc.char_to_token(start)
    last = enc.char_to_token(end - 1)
    return first, last


rows = lantern.data.ticket_entities("test")
rows = [r for r in rows if r["spans"]]
for row in rows[:5]:
    enc = tok(row["text"])
    span = row["spans"][0]
    first, last = span_to_tokens(enc, span["start"], span["end"])
    back = tok.decode(enc["input_ids"][first:last + 1])
    gold = span["text"].lower().replace(" ", "")
    ok = back.replace(" ", "") == gold
    print(f"{span['type']:8} {span['text'][:20]:20}"
          f" {first:2}-{last:2} {back[:20]!r:22} {ok}")
