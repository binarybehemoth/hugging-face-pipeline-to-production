"""30.4: a robot dataset read with plain datasets, without LeRobot."""
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO = "lerobot/pusht"
path = hf_hub_download(REPO, "meta/info.json",
                       repo_type="dataset")
info = json.loads(Path(path).read_text())
print(info["codebase_version"], "|", info["total_episodes"],
      "episodes |", info["total_frames"], "frames at",
      info["fps"], "Hz")
frames = load_dataset(REPO, split="train")
print(frames.num_rows, "rows |", list(info["features"])[:3])
print("state", frames[0]["observation.state"],
      "-> action", frames[0]["action"])
