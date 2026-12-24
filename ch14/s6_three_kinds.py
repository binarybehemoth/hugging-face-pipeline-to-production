import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(repo)
t5 = AutoModelForSeq2SeqLM.from_pretrained(repo)
print(type(t5).__name__, f"{t5.num_parameters():,} parameters")
print([name for name, _ in t5.named_children()])
enc = tok("Translate English to German: The tent arrived today.",
          return_tensors="pt")
ids = t5.generate(**enc, max_new_tokens=20)
print(ids[0, :3].tolist(),
      repr(tok.decode(ids[0], skip_special_tokens=True)))

labels = tok("Das Zelt kam heute an.",
             return_tensors="pt").input_ids
with torch.no_grad():
    out = t5(**enc, labels=labels)
print(type(out).__name__, "| encoder",
      tuple(out.encoder_last_hidden_state.shape), "| logits",
      tuple(out.logits.shape))
