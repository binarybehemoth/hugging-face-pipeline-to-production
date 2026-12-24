from smolagents import CodeAgent, LogLevel
from smolagents import TransformersModel, tool
from lantern import shop, show

tools = [tool(f) for f in shop.TOOLS]
model = TransformersModel(
    model_id="Qwen/Qwen3-0.6B", max_new_tokens=320,
    do_sample=False,
    apply_chat_template_kwargs={"enable_thinking": False})
agent = CodeAgent(tools=tools, model=model, max_steps=4,
                  verbosity_level=LogLevel.OFF)
answer = agent.run(
    "How much does the Emberline Spark 2 Stove cost?")
print(repr(answer), "|", model.model.device, model.model.dtype)
for step in agent.memory.steps[1:]:          # [0] is the task
    print(f"-- step {step.step_number} ran:")
    print(show.safe(step.code_action))
