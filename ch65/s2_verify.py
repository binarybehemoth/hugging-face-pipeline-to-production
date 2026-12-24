import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

import lantern

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
api = HfApi(token=False)
shutil.rmtree(lantern.work("ch65/deploy"), ignore_errors=True)
folder = Path(snapshot_download(
    REPO, revision=REV, allow_patterns=["*.json"],
    local_dir=lantern.work("ch65/deploy")))


def verify():
    r = api.verify_repo_checksums(REPO, revision=REV,
                                  local_dir=folder)
    print(f"checked {r.checked_count},"
          f" missing {len(r.missing_paths)},"
          f" mismatches {len(r.mismatches)}")
    for m in r.mismatches:
        print(" ", m["path"], m["algorithm"], m["expected"][:12],
              "->", m["actual"][:12])


verify()
config = folder / "config.json"
text = config.read_text()
config.write_text(text.replace('"tie_word_embeddings": true',
                               '"tie_word_embeddings": false'))
verify()
