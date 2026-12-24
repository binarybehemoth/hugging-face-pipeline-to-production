from collections import Counter

from transformers import AutoTokenizer

from ch36.build import chat_dataset
from lantern import data

ds = chat_dataset()                     # 1,000 / 100 / 100 chats
tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-1.7B-Instruct")
for split in ("train", "validation", "test"):
    chats = ds[split]["messages"]
    kinds = Counter(c["kind"] for c in data.chats(split))
    replies = [m["content"] for chat in chats for m in chat
               if m["role"] == "assistant"]
    ok = sum(data.check_style(r)["ok"] for r in replies)
    n = [len(tok.apply_chat_template(chat)["input_ids"])
         for chat in chats]
    mean = sum(n) / len(n)
    print(f"{split:10} {len(chats):5} chats  style {ok}/"
          f"{len(replies)}  tokens {mean:.0f} mean, {max(n)} max")
    print("          ", dict(kinds))
roles = {m["role"] for c in ds["train"]["messages"] for m in c}
print("roles in train:", sorted(roles))
