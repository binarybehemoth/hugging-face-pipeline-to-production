import numpy as np
from transformers import PrinterCallback, Trainer

from common import args, new_model, splits, tok
from lantern import show



def pad_to_128(batch):
    pairs = {k: batch[k] for k in ("input_ids", "attention_mask")}
    return tok.pad(pairs, padding="max_length", max_length=128)


dynamic = splits["train"]                 # unpadded, as tokenized
padded = dynamic.map(pad_to_128, batched=True)
ways = {"padded to 128 in map": (padded, "random"),
        "dynamic padding": (dynamic, "random"),
        "dynamic + group_by_length": (dynamic, "group_by_length")}
rows = []
for name, (data, sampling) in ways.items():
    trainer = Trainer(model=new_model(), train_dataset=data,
                      processing_class=tok,
                      args=args("padding", epochs=1,
                                train_sampling_strategy=sampling))
    trainer.remove_callback(PrinterCallback)
    widths = [batch["input_ids"].shape[1]
              for batch in trainer.get_train_dataloader()]
    seconds = trainer.train().metrics["train_runtime"]
    rows.append([name, f"{seconds:.1f} s",
                 f"{np.mean(widths):.1f}",
                 f"{min(widths)}-{max(widths)}"])
show.table(rows, headers=["one epoch, 500 tickets", "time",
                          "width", "range"])
