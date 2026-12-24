import httpx
from transformers.pipelines import SUPPORTED_TASKS

from lantern import show

hub = httpx.get("https://huggingface.co/api/tasks").json()
local = set(SUPPORTED_TASKS)
print(len(hub), "Hub tasks,", len(local), "pipeline tasks,",
      len(local & hub.keys()), "in both")
print("pipeline tasks that are not Hub tasks:")
show.say(", ".join(sorted(local - hub.keys())), indent="  ")
missing = sorted(hub.keys() - local)
print(len(missing), "Hub tasks without a pipeline, among them:")
wanted = ["question-answering", "summarization",
          "sentence-similarity", "text-to-image"]
show.say(", ".join(t for t in wanted if t in missing),
         indent="  ")
task = hub["sentence-similarity"]
print(task["label"] + ":", ", ".join(task["libraries"]))
