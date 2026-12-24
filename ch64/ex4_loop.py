"""Exercise 4: a loop of your own on MCPClient (at most 3 turns)."""
import asyncio
import sys
from pathlib import Path

from huggingface_hub import MCPClient

from ch56.server import local_server
from lantern.show import cut, safe, say

MODEL = "Qwen/Qwen3-0.6B"
DESK = Path(__file__).parents[1] / "ch63" / "order_desk_mcp.py"


async def loop(base, question, max_turns=3):
    async with MCPClient(model=MODEL, base_url=base) as client:
        await client.add_mcp_server("stdio", command=sys.executable,
                                    args=[str(DESK)])
        messages = [{"role": "system", "content": "You are the order"
                     " desk of Larch & Lantern. Use the tools."},
                    {"role": "user", "content": question}]
        for turn in range(1, max_turns + 1):
            tool_messages = 0
            async for item in client.process_single_turn_with_tools(
                    messages):
                if not hasattr(item, "choices"):    # a tool result
                    tool_messages += 1
                    print(f"turn {turn}: {item.name} ->",
                          cut(safe(" ".join(item.content.split())), 40))
            if tool_messages == 0:
                break
        say(f"{turn} requests; answer: "
            + safe(messages[-1]["content"].strip()))


with local_server(MODEL, 21642, device="cpu", dtype="float32",
                  extra_args=["--reasoning", "off",
                              "--default-seed", "0"],
                  log_file=Path(__file__).parents[1] / "work"
                  / "ch64" / "ex4.log") as base:
    asyncio.run(loop(base, "What did I buy in order LL-48252,"
                           " and where is that parcel now?"))
