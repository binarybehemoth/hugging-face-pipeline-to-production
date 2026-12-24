from huggingface_hub import HfApi

from lantern import show

api = HfApi(token=False)                        # anonymous reads
for repo in ["HuggingFaceTB/SmolLM2-360M-Instruct",
             "Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM3-3B"]:
    info = api.model_info(repo,
                          expand=["cardData", "evalResults"])
    old = info.card_data.eval_results or []     # model-index
    new = info.eval_results or []               # .eval_results/
    print(f"{repo.split('/')[1]}: model-index {len(old)},"
          f" .eval_results {len(new)}")
    for e in new:
        show.say(f"{e.dataset_id} {e.task_id} {e.value}, from the"
                 f" {e.source_name}: {e.notes}", indent="  ")
