from sentence_transformers import (SentenceTransformer,
                                   mine_hard_negatives)

from ch48.retriever import BASE, corpus, train_pairs
from lantern import show

model = SentenceTransformer(BASE)
mined = mine_hard_negatives(
    train_pairs(), model, corpus=list(corpus().values()),
    range_min=10, range_max=50, relative_margin=0.05,
    num_negatives=1, sampling_strategy="top",
    output_format="triplet", batch_size=128, verbose=False)
print(mined.num_rows, "triplets:", mined.column_names)
for column, text in mined[0].items():
    print(f"{column:9}", show.cut(text.replace("\n", " | "), 55))
