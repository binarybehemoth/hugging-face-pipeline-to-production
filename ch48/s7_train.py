import contextlib
import io
import json

from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, score_run, search
from ch48.retriever import BASE, train_retriever
from lantern import data, hw, show

hw.cap_gpu_memory()                # raise instead of spilling
with hw.peak() as p:
    path = train_retriever()       # work/ch48/bge-small-handbook
log = json.loads((path / "trainer_state.json").read_text())
val = [h["eval_val_cosine_mrr@10"] for h in log["log_history"]
       if "eval_val_cosine_mrr@10" in h]
print(f"{log['global_step']} steps in {p.seconds:.0f} s, "
      f"peak GPU {p.gpu_mb:,.0f} MB")
print("validation MRR@10 by epoch:", *(f"{x:.3f}" for x in val))

questions = [q["question"] for q in data.questions()]
gold = [q["passage_ids"] for q in data.questions()]
rows = []
for label, name in (("bge-small", BASE), ("tuned", path)):
    note = io.StringIO()
    with contextlib.redirect_stdout(note):      # "building ..."
        ids, matrix = ensure_index(name)        # Chapter 25
    if note.getvalue():
        show.say(note.getvalue().strip())
    model = SentenceTransformer(str(name))
    vecs = model.encode_query(questions,
                              normalize_embeddings=True)
    result = score_run(search(vecs, matrix, ids), gold)
    keys = ("recall@1", "recall@5", "recall@10", "mrr@10")
    rows.append({"model": label, **{k: result[k] for k in keys}})
show.table(rows)
print(model.device, next(model.parameters()).dtype)
