from smolagents import Tool, tool
from lantern import shop

class OrderTotal(Tool):
    name = "order_total"
    description = "Total of an order in USD, shipping included."
    inputs = {"order_id": {"type": "string",
                           "description": "The order id."}}
    output_type = "number"

    def forward(self, order_id: str) -> float:
        return shop.get_order(order_id)["total"]

print(OrderTotal()(order_id="LL-48213"))
print(tool(shop.get_order).to_code_prompt())    # function form
