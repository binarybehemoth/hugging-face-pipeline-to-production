from huggingface_hub import HfApi

api = HfApi()
repo = "your-name/ticket-router"
coll = api.create_collection("Ticket router", private=True)
coll = api.add_collection_item(coll.slug, repo, "model",
                               note="8 intents")
print(coll.slug, [item.item_id for item in coll.items])
