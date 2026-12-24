import sys
from pathlib import Path

from mcp import StdioServerParameters
from smolagents import MCPClient

server = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).with_name("order_desk_mcp.py"))])
with MCPClient(server, structured_output=True) as tools:
    print([t.name for t in tools], type(tools[1]).__name__)
    parcel = tools[1](order_id="LL-48225")
    print(parcel["status"], parcel["last_scan"]["place"],
          "| stuck:", parcel["stuck"])
