import sys
from pathlib import Path

from mcp import StdioServerParameters
from smolagents import MCPClient

server = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).with_name("ex1_cancel_server.py"))])
with MCPClient(server, structured_output=True) as tools:
    cancel = {t.name: t for t in tools}["cancel_order"]
    for order_id in ("LL-48201", "LL-48213"):
        print(order_id, cancel(order_id=order_id))
