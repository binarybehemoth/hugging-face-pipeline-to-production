import re

import datasets
import torch
import transformers
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import lantern
from lantern import show

datasets.disable_progress_bars()
transformers.logging.set_verbosity_error()

M = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32)
S = {"role": "system", "content": "You are Lantern."}
U = {"role": "user", "content": "Do you ship to Canada?"}
A = {"role": "assistant", "content": "Yes, USD 24.00.\n[hb-008]"}
shapes = [("text", {"text": "Q: Do you ship?\nA: Yes."}, False),
          ("messages", {"messages": [S, U, A]}, False),
          ("messages, replies", {"messages": [S, U, A]}, True),
          ("prompt+completion", {"prompt": [S, U],
                                 "completion": [A]}, False)]
rows = []
for name, row, only in shapes:
    cfg = SFTConfig(output_dir=str(lantern.work("ch36/sft-qwen")),
                    use_cpu=True, assistant_only_loss=only)
    tr = SFTTrainer(model, args=cfg, processing_class=tok,
                    train_dataset=Dataset.from_list([row]))
    labels = tr.data_collator([tr.train_dataset[0]])["labels"]
    text = tok.decode(tr.train_dataset[0]["input_ids"])
    roles = re.findall(r"<\|im_start\|>(\w+)", text)
    rows.append({"shape": name, "tokens": labels.numel(),
                 "in loss": int((labels != -100).sum()),
                 "roles": ",".join(roles) or "-"})
show.table(rows)
print(repr(text))
print("pad token:", tok.pad_token, "| eos token:", tok.eos_token)
