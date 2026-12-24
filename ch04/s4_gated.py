from huggingface_hub import HfApi, hf_hub_download

HfApi().auth_check("google/gemma-3-270m")  # raises until approved
hf_hub_download("google/gemma-3-270m", "config.json")
