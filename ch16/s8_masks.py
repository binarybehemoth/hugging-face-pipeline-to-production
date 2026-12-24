from transformers import AutoTokenizer

from ch16.shop_chat import CHAT

tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M-Instruct")
pair = CHAT[:3]
text = tok.apply_chat_template(pair, tokenize=False)
out = tok.apply_chat_template(
    pair, return_assistant_tokens_mask=True)
print(sum(out["assistant_masks"]), "of", len(out["input_ids"]),
      "tokens marked")
tok.chat_template = r"""{% for m in messages %}
<|im_start|>{{ m.role }}
{% if m.role == 'assistant' %}
{% generation %}{{ m.content }}<|im_end|>{% endgeneration %}
{{- '\n' -}}
{% else %}
{{ m.content }}<|im_end|>
{% endif %}
{% endfor %}"""
print("same text:", tok.apply_chat_template(pair, tokenize=False)
      == text)
out = tok.apply_chat_template(
    pair, return_assistant_tokens_mask=True, return_tensors="pt")
ids, mask = out["input_ids"][0], out["assistant_masks"][0]
labels = ids.masked_fill(mask == 0, -100)
print((labels != -100).sum().item(), "trainable:",
      repr(tok.decode(ids[mask == 1])))
