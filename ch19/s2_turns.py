import json

from transformers import AutoTokenizer

from lantern import shop

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
msgs = [{"role": "system", "content": "You are the order desk."},
        {"role": "user", "content": "Where is order LL-48213?"}]
call = {"name": "track_parcel",
        "arguments": {"order_id": "LL-48213"}}
status = shop.track_parcel("LL-48213")["status"]
turns = [{"role": "assistant", "content": "", "tool_calls":
          [{"type": "function", "function": call}]},
         {"role": "tool",
          "content": json.dumps({"status": status})}]
text = tok.apply_chat_template(msgs + turns, tools=shop.TOOLS,
                               tokenize=False)
print(text[text.index("<|im_start|>assistant"):], end="")

for repo in ("Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    t = AutoTokenizer.from_pretrained(repo)
    n = [len(t.apply_chat_template(msgs, tools=tools)["input_ids"])
         for tools in (None, shop.TOOLS[:2], shop.TOOLS)]
    print(f"{repo.split('/')[1]:22} 0, 2, 4 tools: {n} tokens")
