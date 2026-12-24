from smolagents import CodeAgent, LogLevel, ToolCallingAgent
from smolagents import TransformersModel, tool

import lantern
from lantern import hw, shop, show
from ch63.desk import TASKS, score

# cut down: 5 tasks, 200 new tokens a step (keeps the run short)
tools = [tool(f) for f in shop.TOOLS]
model = TransformersModel(
    model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
    max_new_tokens=200, do_sample=False)
for cls in (ToolCallingAgent, CodeAgent):
    agent = cls(tools=tools, model=model, max_steps=4,
                verbosity_level=LogLevel.OFF)
    log = lantern.work(f"ch63/desk-360m-{cls.__name__}.json")
    with hw.peak() as p:
        r = score(agent, tasks=TASKS[:5], show=False, save=log)
    rows = r["rows"]
    print(f"{cls.__name__}: {r['right']}/{r['total']} right in"
          f" {r['seconds']:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")
    print(f"  {sum(x['errors'] for x in rows)} step errors,"
          f" {sum(len(x['calls']) for x in rows)} tool calls")
    for x in rows[:2]:
        text = show.safe(" ".join(x["answer"].split()))
        print(f"  task {x['task']}:", show.cut(text, 50))
