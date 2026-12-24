from huggingface_hub import HfApi

import lantern

api = HfApi()
api.create_bucket("your-name/runs", private=True, exist_ok=True)
plan = api.sync_bucket(str(lantern.work("ch62/local-test")),
                       "hf://buckets/your-name/runs/test")
print(plan.summary())                 # uploads, skips, bytes
for f in api.list_bucket_tree("your-name/runs", prefix="test"):
    print(f.path, getattr(f, "size", "folder"))
api.batch_bucket_files("your-name/runs",
                       delete=["test/training_args.bin"])
