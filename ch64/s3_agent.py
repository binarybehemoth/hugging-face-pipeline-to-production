import asyncio
import json
import sys
from pathlib import Path

from huggingface_hub import Agent

import lantern
from ch56.server import local_server
from lantern.show import cut, safe, wrap


def show(messages):
    """Print each message but the system one, wrapped to the page."""
    for m in messages[1:]:
        text = m.get("content") or ""
        for call in m.get("tool_calls") or []:
            f = call["function"]
            text = f"call {f['name']} {f['arguments']}"
        n = 54 if m["role"] == "tool" else 400   # shorten the JSON
        text = wrap(cut(safe(" ".join(text.split())), n), 55)
        for i, line in enumerate(text.split("\n")):
            print(f"{m['role'] if i == 0 else '':11}{line}")


MODEL = "Qwen/Qwen3-0.6B"
DESK = Path(__file__).parents[1] / "ch63" / "order_desk_mcp.py"
SERVER = {"type": "stdio", "command": sys.executable,
          "args": [str(DESK)]}
PROMPT = ("You are the order desk of Larch & Lantern."
          " Use the tools.")


async def ask(base, question):
    async with Agent(model=MODEL, base_url=base, servers=[SERVER],
                     prompt=PROMPT) as agent:
        await agent.load_tools()
        print([t.function.name for t in agent.available_tools])
        items = [i async for i in agent.run(question)]  # streamed
        n = sum(hasattr(i, "choices") for i in items)
        print(n, "chunks,", len(items) - n, "tool message")
        return agent.messages


WORK = lantern.work("ch64")
QUESTION = "Where is order LL-48225 right now?"
ARGS = ["--reasoning", "off", "--default-seed", "0"]
with local_server(MODEL, 21640, device="cpu", dtype="float32",
                  extra_args=ARGS,
                  log_file=WORK / "serve.log") as base:
    messages = asyncio.run(ask(base, QUESTION))
show(messages)
text = json.dumps(messages, indent=1)
(WORK / "run.json").write_text(text, encoding="utf-8")
