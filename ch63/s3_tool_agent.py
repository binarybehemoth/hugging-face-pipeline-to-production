from smolagents import LogLevel, ToolCallingAgent
from smolagents import TransformersModel, tool
from lantern import shop, show

tools = [tool(f) for f in shop.TOOLS]
model = TransformersModel(
    model_id="Qwen/Qwen3-0.6B", max_new_tokens=320,
    do_sample=False,
    apply_chat_template_kwargs={"enable_thinking": False})
agent = ToolCallingAgent(tools=tools, model=model, max_steps=4,
                         verbosity_level=LogLevel.OFF)
answer = agent.run("What is the status of order LL-48201?")
print("answer:", answer)
for step in agent.memory.steps[1:]:          # [0] is the task
    text = " ".join(step.model_output.split())
    print(f"step {step.step_number} wrote:", show.cut(text, 46))
    c = step.tool_calls[0]
    print("  call:", show.cut(f"{c.name} {c.arguments}", 57))
