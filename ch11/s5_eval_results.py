import yaml
from huggingface_hub import HfApi, eval_result_entries_to_yaml

api = HfApi(token=False)
old = api.model_info(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    expand=["cardData", "evalResults"])
r = old.card_data.eval_results[0]
print("old: model-index ->", r.dataset_type, r.dataset_config,
      r.dataset_split, r.metric_type, f"{r.metric_value:.4f}",
      "verified" if r.verified else "")
print("     eval_results ->", old.eval_results)

MINI = "sentence-transformers/all-MiniLM-L6-v2"
new = api.model_info(MINI, expand=["evalResults"])
print("new:", len(new.eval_results), "entries; on main:",
      api.file_exists(MINI, ".eval_results/ArguAna.yaml"))
rows = eval_result_entries_to_yaml(new.eval_results[:1])
print(yaml.safe_dump(rows, sort_keys=False).rstrip())
