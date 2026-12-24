import contextlib
import io

from smolagents import MCPClient, Tool

mcp_url = "https://gradio-mcp-tools.hf.space/gradio_api/mcp/"
with MCPClient({"url": mcp_url, "transport": "streamable-http"},
               structured_output=False) as tools:
    print(len(tools), "tools, first:", tools[0].name)
    print(tools[0](n="84"))

with contextlib.redirect_stdout(io.StringIO()):  # "Loaded as API"
    factor = Tool.from_space(
        "gradio/mcp_tools", name="prime_factors",
        description="Factor an integer into primes.",
        api_name="/prime_factors")
print(factor.name, list(factor.inputs), factor("2026"))
