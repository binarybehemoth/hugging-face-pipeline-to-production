"""Exercises 16.2, 16.3 and 16.4 (CPU, a few seconds)."""
from transformers import AutoTokenizer

from lantern import data

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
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

print("-- exercise 2: a template that refuses tools")
tok = AutoTokenizer.from_pretrained(REPO)
tok.chat_template = (
    "{% if tools %}{{ raise_exception('This template does not"
    " support tools; got ' ~ (tools | length) ~ '.') }}{% endif %}"
    + SHOP)


def get_order(order_id: str) -> dict:
    """Look up an order.

    Args:
        order_id: The order id, such as LL-48213.
    """
    return {}


msgs = [{"role": "user", "content": "Where is LL-48213?"}]
print(repr(tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)[:40]))
try:
    tok.apply_chat_template(msgs, tools=[get_order], tokenize=False)
except Exception as e:
    print(f"{type(e).__module__}.{type(e).__name__}: {e}")

print("-- exercise 3: documents in the system turn")
tok = AutoTokenizer.from_pretrained(REPO)
tok.chat_template = r"""{% if messages[0].role == 'system' %}
{% set ns = namespace(s=messages[0].content) %}
{% else %}
{% set ns = namespace(s='You are the assistant of Larch & Lantern.') %}
{% endif %}
{% if documents %}
{% set ns.s = ns.s + '\nAnswer from these documents:' %}
{% for d in documents %}
{% set ns.s = ns.s + '\n[' + d.title + '] ' + d.text %}
{% endfor %}
{% endif %}
<|im_start|>system
{{ ns.s }}<|im_end|>
{% for m in messages if m.role != 'system' %}
<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}
{% if add_generation_prompt %}
<|im_start|>assistant
{% endif %}"""
docs = [{"title": "hb-001", "text": "Returns are accepted within 30 days."},
        {"title": "hb-007", "text": "Standard delivery takes 3 to 6"
                                    " business days."}]
print(tok.apply_chat_template(msgs, documents=docs, tokenize=False,
                              add_generation_prompt=True))
print("without documents:")
print(tok.apply_chat_template(msgs, tokenize=False,
                              add_generation_prompt=True))

print("-- exercise 4: share of trained tokens")
tok = AutoTokenizer.from_pretrained(REPO)
tok.chat_template = r"""{% for m in messages %}
<|im_start|>{{ m.role }}
{% if m.role == 'assistant' %}
{% generation %}{{ m.content }}<|im_end|>{% endgeneration %}
{{- '\n' -}}
{% else %}
{{ m.content }}<|im_end|>
{% endif %}
{% endfor %}"""
chats = [c["messages"] for c in data.chats("train")[:50]]
batch = tok.apply_chat_template(chats, padding=True,
                                return_assistant_tokens_mask=True,
                                return_tensors="pt")
mask, att = batch["assistant_masks"], batch["attention_mask"]
labels = batch["input_ids"].masked_fill(mask == 0, -100)
real = int(att.sum())
trained = int((labels != -100).sum())
print(f"{len(chats)} chats, {real} real tokens, {trained} trained"
      f" = {trained / real:.1%}")
sys_ids = tok(chats[0][0]["content"])["input_ids"]
print("system prompt:", len(sys_ids), "tokens per conversation")
