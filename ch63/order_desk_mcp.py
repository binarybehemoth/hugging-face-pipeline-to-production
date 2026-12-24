"""The order desk of Larch & Lantern as an MCP server (stdio)."""
from mcp.server.fastmcp import FastMCP
from lantern import shop

server = FastMCP("order-desk", log_level="WARNING")

@server.tool()
def get_order(order_id: str) -> dict:
    """Look up a shop order by its id, such as LL-48213."""
    return shop.get_order(order_id)

@server.tool()
def track_parcel(order_id: str) -> dict:
    """Track the parcel of an order: carrier, status, scans."""
    return shop.track_parcel(order_id)

@server.tool()
def product_info(name: str) -> dict:
    """Find a catalog product by its name (fuzzy match)."""
    return shop.product_info(name)

if __name__ == "__main__":
    server.run()                    # stdio: a client starts us
