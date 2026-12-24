from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset
from lantern import show

chats = chat_dataset()["train"].select(range(64))
for packing in (False, True):
    args = SFTConfig(output_dir=str(lantern.work("ch46/packing")),
                     use_cpu=True, bf16=False, report_to="none",
                     max_length=512, packing=packing)
    trainer = SFTTrainer(
        model="HuggingFaceTB/SmolLM2-135M-Instruct", args=args,
        train_dataset=chats)
    rows = trainer.train_dataset
    batch = trainer.data_collator([rows[0], rows[1]])
    shape = tuple(batch["input_ids"].shape)
    print(f"packing={packing}: {len(rows)} rows, a batch of two"
          f" is {shape}")
    show.say("keys: " + ", ".join(batch), indent="  ")
    if packing:
        starts = (batch["position_ids"][0] == 0).sum()
        print(f"  row 0 holds {starts} chats: positions restart")
