"""Answer 4: the Lantern chat of s4_lantern_chat.py as an MCP tool."""
import asyncio
import contextlib
import io
import runpy

import gradio as gr
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from lantern import show

# run s4_lantern_chat.py once (it prints its own test), keep its function
ns = runpy.run_path("s4_lantern_chat.py", run_name="ex4")
lantern_chat = ns["lantern_chat"]


def ask_lantern(question: str) -> str:
    """Answer a customer's question as Lantern, the shop's assistant.

    Args:
        question: One question about the shop's policies or products.
    """
    *_, reply = lantern_chat(question, [])     # the last streamed text
    return reply


async def use(url, arguments):
    async with streamablehttp_client(url + "gradio_api/mcp/") as s:
        async with ClientSession(s[0], s[1]) as session:
            await session.initialize()
            for tool in (await session.list_tools()).tools:
                show.say(f"{tool.name}: {tool.description!r}")
                show.say("  schema: " + str(tool.inputSchema)[:120])
                result = await session.call_tool(tool.name, arguments)
                show.say("  call -> " + show.safe(result.content[0].text))


apps = [(gr.ChatInterface(lantern_chat), {"message": "Can I return a used stove?"}),
        (gr.Interface(ask_lantern, "text", "text"), {"question": "Can I return a used stove?"})]
for app, arguments in apps:
    with contextlib.redirect_stdout(io.StringIO()):
        _, url, _ = app.launch(server_name="127.0.0.1", server_port=21603,
                               prevent_thread_lock=True, quiet=True,
                               mcp_server=True)
    try:
        asyncio.run(use(url, arguments))
    finally:
        app.close(verbose=False)
