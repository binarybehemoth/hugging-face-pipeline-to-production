from transformers import AutoTokenizer

from ch19.agent import RESPONSE_TEMPLATE
from lantern import shop, show

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
msgs = [{"role": "user", "content": "What is in order LL-48252?"}]
prompt = tok.apply_chat_template(
    msgs, tools=shop.TOOLS, tokenize=False,
    add_generation_prompt=True, enable_thinking=False)
body = ('{"name": "get_order", "arguments": {"order_id": '
        '"LL-48252"}}\n</tool_call><|im_end|>')
enc = lambda s: tok.encode(s, add_special_tokens=False)
# <tool_call> spelled as four ordinary tokens, as in case TC-011
ids = enc("<") + enc("tool_call>\n") + enc(body)
print(ids[:4], "control token:", enc("<tool_call>"))
for r, p in ((ids, enc(prompt)), (tok.decode(ids), prompt)):
    msg = tok.parse_response(r, schema=RESPONSE_TEMPLATE,
                             prefix=p)
    form = "ids: " if isinstance(r, list) else "text:"
    show.say(f"{form} {show.cut(str(msg), 112)}")
