import torch
from datasets import load_dataset
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

SST = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModelForSequenceClassification.from_pretrained(SST)
own = AutoTokenizer.from_pretrained(SST)
rows = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                    split="validation").shuffle(seed=0)[:200]
gold = torch.tensor(rows["label"])


def accuracy(tok):
    enc = tok(rows["text"], padding=True, truncation=True,
              max_length=128, return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"])
    return f"{(out.logits.argmax(-1) == gold).float().mean():.3f}"


for repo in [SST, "sentence-transformers/all-MiniLM-L6-v2",
             "hf-internal-testing/tiny-random-bert",
             "HuggingFaceTB/SmolLM2-135M-Instruct"]:
    tok = AutoTokenizer.from_pretrained(repo)
    ids = tok("The zipper broke.")["input_ids"]
    try:
        acc = accuracy(tok)
        seen = " ".join(own.convert_ids_to_tokens(ids)[1:4])
    except IndexError as e:
        acc, seen = "IndexError", str(e)
    name = "its own" if repo == SST else repo.split("/")[1]
    print(f"{name:21} {acc:>6} {seen}")
