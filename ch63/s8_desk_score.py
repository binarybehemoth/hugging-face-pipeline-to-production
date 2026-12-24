from collections import Counter

from smolagents import CodeAgent, LogLevel, ToolCallingAgent
from smolagents import TransformersModel, tool

import lantern
from lantern import hw, shop, show
from ch63.desk import score

tools = [tool(f) for f in shop.TOOLS]
model = TransformersModel(
    model_id="Qwen/Qwen3-0.6B", max_new_tokens=320,
    do_sample=False,
    apply_chat_template_kwargs={"enable_thinking": False})
print("device", model.model.device, "| dtype", model.model.dtype)
for cls in (ToolCallingAgent, CodeAgent):
    agent = cls(tools=tools, model=model, max_steps=4,
                verbosity_level=LogLevel.OFF)
    log = lantern.work(f"ch63/desk-qwen3-{cls.__name__}.json")
    with hw.peak() as p:
        r = score(agent, save=log)
    calls = Counter(c for row in r["rows"] for c in row["calls"])
    print(f"{cls.__name__}: {r['right']}/{r['total']} right in"
          f" {r['seconds']:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")
    show.say("calls: " + ", ".join(
        f"{name} {n}" for name, n in sorted(calls.items())))
