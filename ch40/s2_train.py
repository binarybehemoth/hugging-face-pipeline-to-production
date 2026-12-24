from seqeval.metrics import classification_report

from ch40.entities import entity_splits, extract, to_tags
from ch40.entities import train_ner
from lantern import hw

with hw.peak() as p:
    trainer = train_ner()              # saves ch40/entity-model
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
test = entity_splits(trainer.processing_class)["test"]
out = trainer.predict(test)
pred, gold = to_tags(out.predictions.argmax(-1), out.label_ids)
print(classification_report(gold, pred, digits=3))
messages = ["Order LL-48213 with the Venture 40 Pack arrived on"
            " March 2, but Pinecrest Parcel charged me USD 12.50"
            " extra.",
            "my glowmoss trailbeam 300 died after two nights,"
            " order ll-48216"]
for found in extract(messages):
    for e in found:
        print(f"{e['type']:8} {e['start']:>3}:{e['end']:<3}"
              f" {e['score']:.2f}  {e['text']}")
