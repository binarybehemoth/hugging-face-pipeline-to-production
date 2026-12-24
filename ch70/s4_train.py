import json

from datasets import Dataset, concatenate_datasets

import lantern
from ch48.retriever import fit, train_pairs
from lantern import hw

lines = lantern.work("ch70/synthetic.jsonl").read_text(
    encoding="utf-8").splitlines()
rows = [json.loads(line) for line in lines]


def pairs(rs):
    return Dataset.from_list([{"anchor": r["anchor"],
                               "positive": r["positive"]}
                              for r in rs])


variants = {
    "synthetic": pairs(rows),
    "round-trip": pairs([r for r in rows if r["round_trip"]]),
    "synthetic+hand": concatenate_datasets([pairs(rows),
                                            train_pairs()]),
}
for name, dataset in variants.items():
    with hw.peak() as peak:
        model, trainer = fit(dataset=dataset)       # Chapter 48
    model.save_pretrained(str(lantern.work(f"ch70/bge-{name}")))
    print(f"{name:<14} {len(dataset):>5} pairs,"
          f" {trainer.state.global_step:>3} steps,"
          f" {peak.seconds:3.0f} s, peak {peak.gpu_mb:,.0f} MB")
    del model, trainer
    hw.free()
