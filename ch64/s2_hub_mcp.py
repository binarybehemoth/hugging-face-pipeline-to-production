import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = "https://huggingface.co/mcp"
REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"


async def main():
    async with streamable_http_client(URL) as (read, write, _):
        async with ClientSession(read, write) as s:
            init = await s.initialize()
            print(init.serverInfo.name, init.serverInfo.version,
                  "| protocol", init.protocolVersion)
            tools = (await s.list_tools()).tools
            print("tools:", [t.name for t in tools])
            print("read-only:", all(t.annotations.readOnlyHint
                                    for t in tools))
            op = {"cmd": "ls", "args": ["hf://models/" + REPO]}
            r = await s.call_tool("hf_fs", {"operations": [op]})
            for line in r.content[0].text.splitlines():
                if "lfs" in line:
                    print(line)


asyncio.run(main())
