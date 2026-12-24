from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification

from ch49.common import run

REPO = "your-name/ticket-router"          # private (section 38.8)
api = HfApi()
api.create_branch(REPO, branch="exp-lr-1e-4", exist_ok=True)
losses, trainer = run("exp", learning_rate=1e-4,
                      hub_model_id=REPO, hub_private_repo=True)
commit = trainer.push_to_hub("lr 1e-4, 500 tickets",
                             revision="exp-lr-1e-4")
api.create_tag(REPO, tag="v1.1-rc1", revision=commit.oid,
               tag_message="candidate: lr 1e-4")
model = AutoModelForSequenceClassification.from_pretrained(
    REPO, revision="v1.1-rc1")            # this exact commit
