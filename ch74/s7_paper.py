from huggingface_hub import HfApi

from lantern import show

api = HfApi(token=False)
paper = api.paper_info("2502.02737")
show.say(paper.title)
print("published", paper.published_at.date(),
      "| upvotes", paper.upvotes)
citing = api.list_models(filter="arxiv:2502.02737")
print("models whose cards link it:", sum(1 for _ in citing))
