import asyncio
import contextlib
import io

import gradio as gr
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from lantern import shop, show


def return_window(order_id: str) -> str:
    """Say whether an order can still be returned (30-day rule).

    Args:
        order_id: The order id, such as LL-48203.
    """
    r = shop.start_return(order_id, "checking only")
    refund = r.get("refund_estimate")
    return r.get("error") or f"Returnable: USD {refund}"


def product_info(name: str) -> dict:
    """Find a product of the Larch & Lantern catalog by name.

    Args:
        name: Part of the product name, such as "spark 2 stove".
    """
    return shop.product_info(name)


with gr.Blocks() as desk:
    name, info = gr.Textbox(label="Product"), gr.JSON()
    gr.Button("Look up").click(product_info, name, info)
    order, answer = gr.Textbox(label="Order id"), gr.Textbox()
    gr.Button("Check return").click(return_window, order, answer)

with contextlib.redirect_stdout(io.StringIO()):   # an emoji line
    _, url, _ = desk.launch(server_name="127.0.0.1",
                            server_port=21609, mcp_server=True,
                            prevent_thread_lock=True, quiet=True)


async def use_tools(endpoint: str) -> None:
    async with streamablehttp_client(endpoint) as streams:
        read, write, _ = streams
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            for tool in tools:
                show.say(f"{tool.name}: {tool.description}")
            result = await session.call_tool(
                "product_info", {"name": "spark 2 stove"})
            show.say(show.cut(result.content[0].text, 120))


try:
    asyncio.run(use_tools(url + "gradio_api/mcp/"))
finally:
    desk.close(verbose=False)
