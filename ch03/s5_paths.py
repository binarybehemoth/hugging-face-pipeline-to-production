import os
from pathlib import Path

from lantern import work

home = work("ch03/hf-home")
os.environ["HF_HOME"] = str(home)       # before the imports below
for name in ("HF_HUB_CACHE", "HF_XET_CACHE",
             "HF_DATASETS_CACHE", "HF_MODULES_CACHE"):
    os.environ.pop(name, None)           # these would win over it

import datasets.config
import transformers.utils.hub as tf_hub
from huggingface_hub import constants

paths = {
    "HF_HOME": constants.HF_HOME,
    "HF_HUB_CACHE": constants.HF_HUB_CACHE,
    "HF_XET_CACHE": constants.HF_XET_CACHE,
    "HF_TOKEN_PATH": constants.HF_TOKEN_PATH,
    "HF_DATASETS_CACHE": datasets.config.HF_DATASETS_CACHE,
    "HF_MODULES_CACHE": tf_hub.HF_MODULES_CACHE,
}
for name, path in paths.items():
    rel = Path(path).relative_to(home.parent).as_posix()
    print(f"{name:18} {rel}")
