from huggingface_hub import HfApi, get_token, hf_hub_download

from lantern import show

api = HfApi()
print("token on this machine:", get_token())
info = api.model_info("distilbert/distilbert-base-uncased",
                      token=False)
print("metadata:", info.id, info.sha[:8], info.pipeline_tag)
hf_hub_download("distilbert/distilbert-base-uncased",
                "config.json", token=False)
print("download: config.json")
llama = "meta-llama/Llama-3.2-1B-Instruct"
print("card of a gated model: gated =",
      api.model_info(llama, token=False).gated)
calls = {"gated file": lambda: hf_hub_download(
             llama, "config.json", token=False),
         "private or missing": lambda: api.model_info(
             "your-name/ticket-router", token=False),
         "whoami": api.whoami}
rows = []
for name, call in calls.items():
    try:
        call()
    except OSError as e:
        status = getattr(getattr(e, "response", None),
                         "status_code", "-")
        rows.append({"call": name, "error": type(e).__name__,
                     "HTTP": status})
show.table(rows)
