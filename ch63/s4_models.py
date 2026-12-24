import time

from smolagents import LogLevel, OpenAIModel, ToolCallingAgent
from smolagents import tool
from lantern import shop
from ch56.server import local_server

tools = [tool(f) for f in shop.TOOLS]
with local_server("Qwen/Qwen3-0.6B", 21630, device="cpu",
                  dtype="float32",
                  extra_args=["--reasoning", "off"]) as base:
    model = OpenAIModel(model_id="Qwen/Qwen3-0.6B",
                        api_base=base + "/v1",
                        api_key="not-needed",
                        temperature=0, max_tokens=300)
    agent = ToolCallingAgent(tools=tools, model=model,
                             max_steps=4,
                             verbosity_level=LogLevel.OFF)
    start = time.perf_counter()
    answer = agent.run("Which carrier delivered order LL-48231?")
    seconds = time.perf_counter() - start
steps = len(agent.memory.steps) - 1             # minus the task
print(f"{answer!r} in {seconds:.0f} s on the CPU, {steps} steps")
