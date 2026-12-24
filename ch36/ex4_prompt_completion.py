import datasets
import transformers
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import lantern
from lantern import data

datasets.disable_progress_bars()
transformers.logging.set_verbosity_error()
M = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M)
system = {"role": "system", "content": data.SYSTEM_PROMPT}
rows = []
for pair in data.qa("train")[:5]:
    tag = pair["passage_id"].split("#")[0]
    rows.append({
        "prompt": [system,
                   {"role": "user", "content": pair["question"]}],
        "completion": [{"role": "assistant",
                        "content": f"{pair['answer']}\n[{tag}]"}]})
cfg = SFTConfig(output_dir=str(lantern.work("ch36/sft-pc")),
                use_cpu=True)
tr = SFTTrainer(model, args=cfg, processing_class=tok,
                train_dataset=Dataset.from_list(rows))
batch = tr.data_collator([tr.train_dataset[i] for i in range(5)])
for i in range(5):
    lab = batch["labels"][i]
    real = int(batch["attention_mask"][i].sum())
    kept = lab[lab != -100]
    print(f"row {i}: {real} tokens, {kept.numel()} in loss, "
          f"loss starts {tok.decode(kept[:6])!r}")
ok = [data.check_style(r["completion"][0]["content"])["ok"]
      for r in rows]
print("house style of the five answers:", ok)
