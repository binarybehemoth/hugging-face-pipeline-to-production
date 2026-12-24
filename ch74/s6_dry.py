from huggingface_hub import HfApi

from ch10.wire import dry

api = HfApi()
dry(api.update_repo_settings, "your-name/ticket-router",
    visibility="public")
dry(api.update_repo_settings, "your-name/lantern-assistant",
    gated="auto", visibility="public")
