from transformers import AutoTokenizer

SST = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(SST)
ticket = ("I ordered two Ridgeline 45 packs on March 2 and "
          "was charged twice, USD 258.00 in total; please "
          "refund one.")
ids = tok(ticket, truncation=True, max_length=12)["input_ids"]
print(tok.decode(ids))

win = tok([ticket, "Where is my parcel?"], truncation=True,
          max_length=12, stride=3, return_overflowing_tokens=True)
pairs = zip(win["overflow_to_sample_mapping"], win["input_ids"])
for text_no, ids in pairs:
    print(text_no, tok.decode(ids[1:-1]))
