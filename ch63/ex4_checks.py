from smolagents import LogLevel, ToolCallingAgent
from smolagents import TransformersModel, tool

import lantern
from lantern import shop
from ch63.desk import score


def usd_amounts(answer, memory, agent):
    """House style: amounts as USD 54.00, never with a $ sign."""
    return "$" not in str(answer)


tools = [tool(f) for f in shop.TOOLS]
model = TransformersModel(
    model_id="Qwen/Qwen3-0.6B", max_new_tokens=320,
    do_sample=False,
    apply_chat_template_kwargs={"enable_thinking": False})
agent = ToolCallingAgent(tools=tools, model=model, max_steps=4,
                         verbosity_level=LogLevel.OFF,
                         final_answer_checks=[usd_amounts])
r = score(agent, save=lantern.work("ch63/ex4-checks.json"))
print(f"{r['right']}/{r['total']} right in {r['seconds']:.0f} s")
for row in r["rows"]:
    if row["error_texts"]:
        print(row["task"], row["error_texts"][0][:60])
