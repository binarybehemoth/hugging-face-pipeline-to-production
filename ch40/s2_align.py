from transformers import AutoTokenizer

from ch40.entities import MODEL_ID, align_labels, entity_splits
from lantern import data, show

tok = AutoTokenizer.from_pretrained(MODEL_ID)
row = data.ticket_entities("train")[0]
enc = tok(row["tokens"], is_split_into_words=True)
word_ids = enc.word_ids()
first = align_labels(word_ids, row["ner_tags"], False)
every = align_labels(word_ids, row["ner_tags"], True)
rows = zip(enc.tokens(), word_ids, first, every)
show.table([[p, w, row["ner_tags"][w], f, e]
            for p, w, f, e in list(rows)[7:14]],
           headers=["piece", "word_id", "tag", "first", "every"])
train = entity_splits(tok)["train"]
lengths = [len(ids) for ids in train["input_ids"]]
words = sum(len(r["tokens"])
            for r in data.ticket_entities("train"))
pieces = sum(lengths) - 2 * len(lengths)   # minus [CLS], [SEP]
print(f"train: {words:,} words -> {pieces:,} pieces"
      f" ({pieces / words:.2f} a word); longest {max(lengths)}")
