from datasets import ClassLabel, load_dataset
from huggingface_hub import HfApi

from lantern import data

files = {s: str(data.path(f"tickets/{s}.jsonl"))
         for s in ("train", "validation", "test")}
dd = load_dataset("json", data_files=files)
dd = dd.cast_column("label", ClassLabel(names=list(data.LABELS)))
dd.push_to_hub("your-name/larch-tickets", max_shard_size="500MB",
               private=True, commit_message="Tickets 1.0")
for name in HfApi().list_repo_files("your-name/larch-tickets",
                                    repo_type="dataset"):
    print(name)
