from huggingface_hub import HfApi

from ch10.wire import dry

api = HfApi()
dry(api.update_repo_settings, "your-name/ticket-router", gated="manual")
dry(api.create_collection, "Ticket router", namespace="your-name")
dry(api.create_collection, "Ticket router", namespace="your-name",
    private=True)
