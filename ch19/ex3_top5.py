# Answer to Exercise 3 of Chapter 19: s4_retrieval.py with the top five
# passages. GPU, about 1.5 minutes.
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data

passages = lantern.data.passages()
by_id = {p["id"]: p for p in passages}
qs = [q for q in lantern.data.questions() if len(q["passage_ids"])
      == 1 and q["type"] in ("numeric", "fact")][:20]
repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
mat = vec.fit_transform([p["text"] for p in passages])


def top(q, k):
    sims = (vec.transform([q["question"]]) @ mat.T).toarray()[0]
    return [passages[i]["id"] for i in sims.argsort()[-k:][::-1]]


for k in (3, 5):
    found = tags = 0
    lens = []
    for q in qs:
        ids = top(q, k)
        docs = "".join(f"\n[{by_id[i]['doc_id']}] {by_id[i]['text']}" for i in ids)
        msgs = [{"role": "system", "content": lantern.data.SYSTEM_PROMPT + "\n\nHandbook passages:" + docs},
                {"role": "user", "content": q["question"]}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt").to(model.device)
        lens.append(enc["input_ids"].shape[1])
        out = model.generate(**enc, max_new_tokens=80, do_sample=False)
        reply = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        text = " ".join(reply.lower().split())
        found += all(f.lower() in text for f in q["facts"])
        tags += lantern.data.source_tag(reply) in q["doc_ids"]
    hits = sum(q["passage_ids"][0] in top(q, k) for q in qs)
    print(f"top {k}: gold passage among them {hits}/20, facts {found}/20, right tag {tags}/20, "
          f"median prompt {sorted(lens)[10]} tokens")
