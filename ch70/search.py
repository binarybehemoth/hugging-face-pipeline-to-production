"""Chapter 70: search the shop's handbook, answer with a source.

HandbookSearch(retriever).search(question) -> the best passages;
.answer(questions, model, tok) -> replies with a checked tag.
"""
import re

from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, search
from ch26.rerank import rerank
from lantern import data

RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RULE = ("Answer the question from the handbook passages in the "
        "user's message, in at most two sentences. Then write "
        "the tag of the passage you used, like [hb-007], alone "
        "on the last line.")
TAG = re.compile(r"\[(hb-\d{3})\]")


class HandbookSearch:
    def __init__(self, retriever, reranker=RERANKER, depth=10,
                 keep=3, threshold=-2.16):
        self.encoder = SentenceTransformer(str(retriever))
        self.ids, self.matrix = ensure_index(retriever)
        self.by_id = {p["id"]: p for p in data.passages()}
        self.reranker, self.depth = reranker, depth
        self.keep, self.threshold = keep, threshold
        self.seen = {}                  # question -> passages

    def search(self, question):
        """Top `depth` by embedding, reranked; the best `keep`."""
        if question not in self.seen:
            vec = self.encoder.encode_query(
                [question], normalize_embeddings=True)
            hits = search(vec, self.matrix, self.ids, self.depth)
            texts = {i: self.by_id[i]["text"] for i, _ in hits[0]}
            best = rerank(question, texts, model_id=self.reranker)
            self.seen[question] = [{**self.by_id[i], "score": s}
                                   for i, s in best[:self.keep]]
        return self.seen[question]

    def messages(self, question, found, rule=RULE):
        blocks = "\n\n".join(f"[{p['doc_id']}] {p['text']}"
                             for p in found)
        user = ("Handbook passages:\n\n" + blocks
                + "\n\nQuestion: " + question)
        return [{"role": "system",
                 "content": data.SYSTEM_PROMPT + "\n" + rule},
                {"role": "user", "content": user}]

    def answer(self, questions, model, tok, rule=RULE,
               batch_size=4, **template):
        """One dict per question; below the threshold the program
        refuses and the model is never asked."""
        found = [self.search(q) for q in questions]
        ask = [i for i, f in enumerate(found)
               if f[0]["score"] >= self.threshold]
        replies = {}
        for s in range(0, len(ask), batch_size):
            part = ask[s:s + batch_size]
            enc = tok.apply_chat_template(
                [self.messages(questions[i], found[i], rule)
                 for i in part], add_generation_prompt=True,
                padding=True, return_dict=True,
                return_tensors="pt", **template).to(model.device)
            out = model.generate(**enc, max_new_tokens=96,
                                 do_sample=False)
            new = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new,
                                     skip_special_tokens=True)
            replies.update(zip(part, (t.strip() for t in texts)))
        return [check(questions[i], replies.get(i), found[i])
                for i in range(len(questions))]


def check(question, reply, found):
    """The cited tag, and whether it names a passage shown."""
    reply = data.REFUSAL if reply is None else reply
    refused = "[none]" in reply or "can't answer that" in reply
    tags = TAG.findall(reply)
    tag = None if refused or not tags else tags[-1]
    return {"question": question, "answer": reply, "tag": tag,
            "refused": refused, "passages": found,
            "faithful": tag in {p["doc_id"] for p in found}}


def tally(results, questions):
    """Counts over the gold questions (answerable / not)."""
    n = dict.fromkeys(["right", "faithful", "facts", "refused",
                       "refused_unanswerable"], 0)
    for r, q in zip(results, questions):
        if not q["doc_ids"]:
            n["refused_unanswerable"] += r["refused"]
            continue
        n["right"] += r["tag"] in q["doc_ids"]
        n["faithful"] += r["faithful"]
        n["refused"] += r["refused"]
        n["facts"] += not r["refused"] and all(
            f.lower() in r["answer"].lower() for f in q["facts"])
    return n
