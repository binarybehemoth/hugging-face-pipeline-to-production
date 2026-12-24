from trl import KTOConfig, unpair_preference_dataset

from ch36.build import preference_dataset
from lantern import show

pairs = preference_dataset()["train"]     # 360 pairs
rows = unpair_preference_dataset(pairs)   # one reply per row
print(rows.num_rows, "rows:", ", ".join(rows.column_names))
print("label True in rows 0-359:", sum(rows[:360]["label"]))
for i in (0, 360):                        # one pair, unpaired
    text = rows[i]["completion"][0]["content"]
    show.say(f"row {i}, {rows[i]['label']}: "
             + show.safe(text).replace("\n", " | "))

config = KTOConfig(output_dir="kto", bf16=False)
for name in ("beta", "desirable_weight", "undesirable_weight",
             "learning_rate", "train_sampling_strategy"):
    print(f"{name:24}{getattr(config, name)}")
