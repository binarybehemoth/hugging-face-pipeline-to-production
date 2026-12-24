from huggingface_hub import EvalResult, HfApi, ModelCard

import lantern
from ch10.wire import dry
from ch74.release import PLAN, build


def cleaned():
    """The router of 69.5, retrained without the noisy labels."""
    return lantern.work("ch69/router-cleaned")


if __name__ == "__main__":
    ev = dict(vars(PLAN[0]["eval"][0]), metric_value=0.933)
    item = dict(PLAN[0], source="ex4_v11:cleaned",
                eval=[EvalResult(**ev)], results=(
        "Accuracy 0.933, macro-F1 0.920 on 600 test tickets "
        "(v1.0: 0.922, 0.908; McNemar p = 0.065)."))
    folder = build(item)
    card = ModelCard.load(folder / "README.md")
    card.text = card.text.rstrip() + ("\n| 2026-12-24 | v1.1 | "
        "Retrained without the 40 planted wrong labels |\n")
    card.validate()
    card.save(folder / "README.md")
    print(card.text.splitlines()[-1])
    print("model-index accuracy:", card.data.eval_results[0].metric_value)
    print(sorted(f.name for f in folder.iterdir()))
    api, repo = HfApi(), "your-name/ticket-router"
    dry(api.upload_folder, repo_id=repo, folder_path=folder,
        delete_patterns="*", commit_message="ticket-router v1.1")
    dry(api.create_tag, repo, tag="v1.1",
        tag_message="Retrained without noisy labels")
