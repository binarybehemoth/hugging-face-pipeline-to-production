from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
tickets = ["Where is my parcel?",
           "My Kestrel 2 tent arrived with a torn zipper.",
           "I ordered two Ridgeline 45 packs on March 2 and "
           "was charged twice, USD 258.00 in total; please "
           "refund one."]
try:
    tok(tickets, return_tensors="pt")
except ValueError as e:
    print("ValueError:", str(e).split(",")[0])

cases = {"padding=True": {"padding": True},
         "max_length=16": {"padding": "max_length",
                           "max_length": 16, "truncation": True},
         "padding_side='left'": {"padding": True,
                                 "padding_side": "left"}}
for title, kwargs in cases.items():
    enc = tok(tickets, **kwargs)
    lengths = [len(ids) for ids in enc["input_ids"]]
    mask = "".join(map(str, enc["attention_mask"][0]))
    print(f"{title:20} {str(lengths):12} {mask}")
