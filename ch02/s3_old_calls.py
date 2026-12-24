from transformers import AutoModel, TrainingArguments, pipeline

import lantern
from lantern import show

TINY = "hf-internal-testing/tiny-random-bert"


def attempt(label, fn):
    try:
        result, kind = fn(), "works"
    except Exception as e:
        result, kind = str(e).splitlines()[0], type(e).__name__
    print(f"{label:<47}{kind}")
    print("   ", show.cut(str(result), 62))


def save_pickle():
    folder = lantern.work("ch02/saved")
    AutoModel.from_pretrained(TINY).save_pretrained(
        folder, safe_serialization=False)
    return sorted(p.name for p in folder.iterdir())


attempt('pipeline("summarization", model=TINY)',
        lambda: pipeline("summarization", model=TINY))
attempt('TrainingArguments(evaluation_strategy="epoch")',
        lambda: TrainingArguments(evaluation_strategy="epoch"))
attempt("from_pretrained(TINY, use_auth_token=True)",
        lambda: AutoModel.from_pretrained(TINY,
                                          use_auth_token=True))
attempt("save_pretrained(safe_serialization=False)",
        save_pickle)
attempt("from_pretrained(TINY, from_tf=True)",
        lambda: type(AutoModel.from_pretrained(
            TINY, from_tf=True)).__name__)
