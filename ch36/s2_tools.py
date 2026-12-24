from datasets import Dataset
from transformers import AutoTokenizer
from transformers.utils import get_json_schema
from trl import supports_tool_calling

from lantern import data

tools = [get_json_schema(f) for f in data.TOOLS]
rows = [{"messages": r["messages"], "tools": tools}
        for r in data.tool_calls()]
for how in (None, "use_json"):
    ds = Dataset.from_list(rows, on_mixed_types=how)
    call = ds[0]["messages"][2]["tool_calls"][0]["function"]
    print(f"{how}: {call['arguments']}")
for m in ("HuggingFaceTB/SmolLM2-135M-Instruct",
          "Qwen/Qwen3-0.6B"):
    tok = AutoTokenizer.from_pretrained(m)
    print(m, "renders tools:", supports_tool_calling(tok))
