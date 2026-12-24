from smolagents import LogLevel, OpenAIModel, ToolCallingAgent
from smolagents import tool
from lantern import shop, show
from ch56.server import local_server

seen = []                    # filled by the step callback
tools = [tool(f) for f in shop.TOOLS]
with local_server("Qwen/Qwen3-0.6B", 21630, device="cpu",
                  dtype="float32",
                  extra_args=["--reasoning", "off"]) as base:
    model = OpenAIModel(model_id="Qwen/Qwen3-0.6B",
                        api_base=base + "/v1",
                        api_key="not-needed",
                        temperature=0, max_tokens=300)
    agent = ToolCallingAgent(
        tools=tools, model=model, max_steps=4,
        verbosity_level=LogLevel.ERROR,
        step_callbacks=[lambda s: seen.append(s.step_number)])
    res = agent.run("Which carrier delivered order LL-48231?",
                    return_full_result=True)
print(repr(res.output), res.state,
      f"{res.timing.duration:.0f} s | callback saw steps", seen)
print(res.token_usage)
for s in agent.memory.steps[1:]:             # the ActionSteps
    print(s.step_number, s.tool_calls[0].name,
          f"{s.token_usage.input_tokens:,} tokens in")
    print("  ", show.cut(show.safe(str(s.observations)), 60))
roles = [m.role.value for m in agent.write_memory_to_messages()]
show.say(f"{len(roles)} messages: " + ", ".join(roles))
