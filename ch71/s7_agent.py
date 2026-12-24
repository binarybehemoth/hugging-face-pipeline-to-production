from smolagents import LogLevel, OpenAIModel, ToolCallingAgent
from smolagents import tool

import lantern
from ch57.llama import llama_server
from ch63.desk import score
from lantern import shop

gguf = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
with llama_server(gguf, port=21712) as base:
    model = OpenAIModel(model_id="lantern", api_base=base + "/v1",
                        api_key="none", temperature=0,
                        max_tokens=320)
    agent = ToolCallingAgent(tools=[tool(f) for f in shop.TOOLS],
                             model=model, max_steps=4,
                             verbosity_level=LogLevel.OFF)
    r = score(agent)              # the model chooses the tools
calls = [c for row in r["rows"] for c in row["calls"]]
print(f"{r['right']}/{r['total']} right in {r['seconds']:.0f} s;"
      f" {len(calls)} tool calls,"
      f" {sum(row['errors'] for row in r['rows'])} step errors")
