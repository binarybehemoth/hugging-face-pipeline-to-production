from smolagents import LogLevel, OpenAIModel, ToolCallingAgent
from smolagents import tool
from lantern import shop, show
from ch56.server import local_server

tools = [tool(f) for f in shop.TOOLS]
with local_server("Qwen/Qwen3-0.6B", 21630, device="cpu",
                  dtype="float32",
                  extra_args=["--reasoning", "off"]) as base:
    model = OpenAIModel(model_id="Qwen/Qwen3-0.6B",
                        api_base=base + "/v1",
                        api_key="not-needed",
                        temperature=0, max_tokens=300)
    desk = ToolCallingAgent(
        tools=tools, model=model, max_steps=3,
        verbosity_level=LogLevel.OFF, name="order_desk",
        description="Looks up orders, parcels, products and"
                    " returns of the shop. Give it one question.")
    manager = ToolCallingAgent(
        tools=[], model=model, managed_agents=[desk],
        max_steps=4, verbosity_level=LogLevel.OFF)
    print("manager's tools:", list(manager.tools),
          "| managed:", list(manager.managed_agents))
    answer = manager.run(
        "A customer asks: what does the Emberline Spark 2 Stove"
        " cost? Answer the customer.")
show.say("answer: " + show.safe(str(answer)))
for s in manager.memory.steps[1:]:
    for c in s.tool_calls or []:
        print(f"manager step {s.step_number}:",
              show.cut(f"{c.name} {c.arguments}", 46))
print("steps in order_desk's memory:", len(desk.memory.steps))
