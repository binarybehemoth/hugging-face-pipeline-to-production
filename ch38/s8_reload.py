from transformers import pipeline

from ch38.router import ensure_router

path = ensure_router()
router = pipeline("text-classification", model=str(path))
tickets = ["The lid of my new cook pot came with a dent in it.",
           "Could you ship LL-48213 to my office instead?",
           "Is the Gale Shell Jacket warm enough for skiing?"]
for ticket, result in zip(tickets, router(tickets)):
    label, score = result["label"], result["score"]
    print(f"{label:16} {score:.2f}  {ticket[:40]}")
