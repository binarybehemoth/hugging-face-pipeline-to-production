from huggingface_hub import HfApi

from ch10.wire import dry

api = HfApi()
dry(api.create_repo, "your-name/ticket-router")
dry(api.create_repo, "your-name/ticket-router", private=True)
