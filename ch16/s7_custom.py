from transformers import AutoTokenizer

import lantern
from ch16.shop_chat import CHAT

tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M-Instruct")
SHOP = """{% if messages[0].role != 'system' %}
<|im_start|>system
You are the assistant of Larch & Lantern.
Today is {{ today or 'unknown' }}.<|im_end|>
{% endif %}
{% for m in messages %}
<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}
{% if add_generation_prompt %}
<|im_start|>assistant
{% endif %}"""
TERSE = ("{% for m in messages %}"
         "{{ m.role[0] }}: {{ m.content }}\n{% endfor %}")
before = tok.apply_chat_template(CHAT, tokenize=False)
tok.chat_template = {"default": SHOP, "terse": TERSE}
print(tok.apply_chat_template(CHAT, tokenize=False) == before)
text = tok.apply_chat_template(CHAT[1:2], tokenize=False,
                               today="2026-12-01")
print(text.split("<|im_start|>user")[0], end="")
out = lantern.work("ch16/lantern-template")
tok.save_pretrained(out)
print(sorted(p.relative_to(out).as_posix()
             for p in out.rglob("*.jinja")))
try:
    tok.apply_chat_template(CHAT, chat_template="{{ messages }")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
print(tok.apply_chat_template(CHAT[1:3], tokenize=False,
                              chat_template="terse"), end="")
