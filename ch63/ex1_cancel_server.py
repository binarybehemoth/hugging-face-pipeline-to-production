"""Exercise 1: the order desk server plus a cancel_order tool."""
from mcp.server.fastmcp import FastMCP
from lantern import shop

server = FastMCP("order-desk-cancel", log_level="WARNING")

@server.tool()
def get_order(order_id: str) -> dict:
    """Look up a shop order by its id, such as LL-48213."""
    return shop.get_order(order_id)

@server.tool()
def cancel_order(order_id: str) -> dict:
    """Cancel an order that has not shipped yet (a dry run)."""
    order = shop.get_order(order_id)
    if "error" in order:
        return order
    if order["status"] != "processing":
        return {"error": f"Order {order_id} is {order['status']};"
                         " only processing orders can be cancelled."}
    return {"order_id": order_id, "would_cancel": True,
            "refund": order["total"]}

if __name__ == "__main__":
    server.run()
