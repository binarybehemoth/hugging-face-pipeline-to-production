"""Answer to exercise 4 (Challenge): Qwen3-0.6B as GGUF chooses the
tools, the tuned 1.7B writes the reply from their results."""
import time

from huggingface_hub import snapshot_download
from openai import OpenAI
from smolagents import LogLevel, OpenAIModel, ToolCallingAgent
from smolagents import tool

import lantern
from ch53.gguf import convert, quantize
from ch57.llama import llama_server
from ch63.desk import score
from lantern import data, shop

qwen = lantern.work("ch71/qwen3-0.6b-q4_k_m.gguf")
if not qwen.exists():
    t = time.perf_counter()
    bf16 = lantern.work("ch71/qwen3-0.6b-bf16.gguf")
    convert(snapshot_download("Qwen/Qwen3-0.6B"), bf16,
            model_name="Qwen3 0.6B")
    quantize(bf16, qwen, "Q4_K_M")
    bf16.unlink()
    print(f"Qwen3-0.6B Q4_K_M: {qwen.stat().st_size / 2**20:.0f} MiB"
          f" in {time.perf_counter() - t:.0f} s")
tuned = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
with llama_server(qwen, port=21716, alias="qwen",
                  args=["--reasoning", "off"]) as qb, \
        llama_server(tuned, port=21717) as lb:
    chooser = OpenAIModel(model_id="qwen", api_base=qb + "/v1",
                          api_key="none", temperature=0,
                          max_tokens=320)
    agent = ToolCallingAgent(tools=[tool(f) for f in shop.TOOLS],
                             model=chooser, max_steps=4,
                             verbosity_level=LogLevel.OFF)
    writer = OpenAI(base_url=lb + "/v1", api_key="none")

    def two_models(question):
        agent.run(question)
        seen = [s.observations for s in agent.memory.steps
                if type(s).__name__ == "ActionStep" and s.observations]
        system = (data.TOOL_SYSTEM_PROMPT + "\nResults of the"
                  " shop's tools:\n" + "\n".join(seen))
        r = writer.chat.completions.create(
            model="lantern", temperature=0, max_tokens=96,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}])
        return r.choices[0].message.content.strip()

    alone = score(agent, show=False)
    both = score(two_models)
print(f"Qwen3-0.6B GGUF alone: {alone['right']}/10 in"
      f" {alone['seconds']:.0f} s")
print(f"Qwen chooses, tuned 1.7B writes: {both['right']}/10 in"
      f" {both['seconds']:.0f} s")
for row in both["rows"]:
    print(row["task"], row["ok"], repr(row["answer"][:120]))
