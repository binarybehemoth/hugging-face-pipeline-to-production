import httpx

from ch44.lora import test_chats
from ch51.judge import style_and_content
from ch53.gguf import ensure_gguf, served
from lantern import show


def answer(client, messages):
    """One greedy reply of at most 96 tokens from llama serve."""
    r = client.post("/v1/chat/completions", json={
        "messages": messages, "temperature": 0, "max_tokens": 96})
    return r.json()["choices"][0]["message"]["content"].strip()


prompts, refs = test_chats()             # the 100 test chats
rows, replies = [], {}
for quant in ["BF16", "Q8_0", "Q4_K_M"]:
    with served(ensure_gguf(quant), port=21531) as url, \
            httpx.Client(base_url=url, timeout=120) as client:
        replies[quant] = [answer(client, m) for m in prompts]
    s = style_and_content(replies[quant], refs)
    rows.append({"file": quant, "style": s["style_ok"],
                 "right tag": s["tag_right"], "F1": s["token_f1"],
                 "refused": s["refused"], "words": s["words"]})
show.table(rows, floats=2)
for quant in ["Q8_0", "Q4_K_M"]:
    same = sum(a == b for a, b in zip(replies["BF16"],
                                      replies[quant]))
    print(f"{quant}: {same} of 100 replies identical to BF16")
