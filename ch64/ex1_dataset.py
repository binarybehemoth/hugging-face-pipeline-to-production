import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = "https://huggingface.co/mcp"


async def main():
    async with streamable_http_client(URL) as (read, write, _):
        async with ClientSession(read, write) as s:
            await s.initialize()
            r = await s.call_tool("hub_repo_details", {
                "repo_ids": ["stanfordnlp/imdb"],
                "repo_type": "dataset",
                "operations": ["dataset_structure"]})
            for line in r.content[0].text.splitlines():
                if line.strip():
                    print(line[:66])


asyncio.run(main())
