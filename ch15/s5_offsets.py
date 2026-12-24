from transformers import AutoTokenizer

import lantern

tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
row = next(r for r in lantern.data.ticket_entities("test")
           if r["id"] == "E-1310")
text = row["text"]          # "Can you replace the Ridge 3..."
enc = tok(text, return_offsets_mapping=True)
mine = tok(row["tokens"], is_split_into_words=True)
print(" i token   offsets   text      word  given")
for i in range(10, 15):
    a, b = enc["offset_mapping"][i]
    piece, span = enc.tokens()[i], str((a, b))
    print(f"{i:2} {piece:7} {span:9} {text[a:b]!r:9}"
          f" {enc.word_ids()[i]:4}  {mine.word_ids()[i]:5}")

order = next(s for s in row["spans"] if s["type"] == "ORDER")
start, end = order["start"], order["end"]
first, last = enc.char_to_token(start), enc.char_to_token(end - 1)
print(f"{order['text']} = characters {start}-{end}"
      f" = tokens {first}-{last}")
