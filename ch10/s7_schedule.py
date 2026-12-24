import os

from huggingface_hub import CommitScheduler, HfApi

import lantern

logs = lantern.work("ch10/predictions")
repo = "your-name/router-log"
with CommitScheduler(repo_id=repo, repo_type="dataset", every=10,
                     folder_path=logs, private=True) as scheduler:
    with scheduler.lock, (logs / "day-1.jsonl").open("a") as f:
        f.write('{"ticket": "T-00001", "label": "refund"}\n')
HfApi().create_webhook(url="https://hooks.example.com/router",
                       watched=[{"type": "dataset", "name": repo}],
                       secret=os.environ["WEBHOOK_SECRET"])
