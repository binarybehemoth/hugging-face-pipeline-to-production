from transformers import AutoTokenizer

import lantern

SST = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(SST)
docs = lantern.data.handbook()
lengths = [len(tok(d["text"])["input_ids"]) for d in docs]
longest = docs[lengths.index(max(lengths))]
win = tok(longest["text"], truncation=True, max_length=256,
          stride=32, return_overflowing_tokens=True)
print(longest["id"], max(lengths), "tokens,",
      len(win["input_ids"]), "windows")
print("window lengths:", [len(ids) for ids in win["input_ids"]])
first, second = win["input_ids"][0], win["input_ids"][1]
print("overlap is 32 tokens:", first[-33:-1] == second[1:33])
