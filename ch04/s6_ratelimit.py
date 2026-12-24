from huggingface_hub import constants
from huggingface_hub.utils import (build_hf_headers, get_session,
                                   parse_ratelimit_headers)

repo = "distilbert/distilbert-base-uncased"
for path in [f"/api/models/{repo}",
             f"/{repo}/resolve/main/config.json", f"/{repo}"]:
    r = get_session().head(constants.ENDPOINT + path,
                           headers=build_hf_headers(token=False),
                           follow_redirects=False)
    info = parse_ratelimit_headers(r.headers)
    print(f"{info.resource_type:<10} limit {info.limit:>5}, left"
          f" {info.remaining:>5}, window {info.window_seconds} s")
