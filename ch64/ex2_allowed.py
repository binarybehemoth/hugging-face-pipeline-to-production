"""Exercise 2: the agent of s3_agent.py with only track_parcel."""
import asyncio
import sys
from pathlib import Path

from huggingface_hub import Agent

from ch56.server import local_server
from lantern.show import safe, say

MODEL = "Qwen/Qwen3-0.6B"
DESK = Path(__file__).parents[1] / "ch63" / "order_desk_mcp.py"
SERVER = {"type": "stdio", "command": sys.executable,
          "args": [str(DESK)], "allowed_tools": ["track_parcel"]}
PROMPT = ("You are the order desk of Larch & Lantern."
          " Use the tools.")


async def ask(base, question):
    async with Agent(model=MODEL, base_url=base, servers=[SERVER],
                     prompt=PROMPT) as agent:
        await agent.load_tools()
        print([t.function.name for t in agent.available_tools])
        async for _ in agent.run(question):
            pass
        for m in agent.messages[2:]:
            calls = [c["function"]["name"]
                     for c in m.get("tool_calls") or []]
            say(f"{m['role']}: " + (f"calls {calls}" if calls else
                                    safe(m.get("content") or "")))


ARGS = ["--reasoning", "off", "--default-seed", "0"]
with local_server(MODEL, 21641, device="cpu", dtype="float32",
                  extra_args=ARGS) as base:
    asyncio.run(ask(base, "How much does the Emberline Spark 2"
                          " Stove cost?"))
