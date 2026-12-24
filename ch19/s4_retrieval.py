from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data

passages = lantern.data.passages()
by_id = {p["id"]: p for p in passages}
qs = [q for q in lantern.data.questions() if len(q["passage_ids"])
      == 1 and q["type"] in ("numeric", "fact")][:20]
repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")

vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
mat = vec.fit_transform([p["text"] for p in passages])


def top3(q):
    sims = (vec.transform([q["question"]]) @ mat.T).toarray()[0]
    return [passages[i]["id"] for i in sims.argsort()[-3:][::-1]]


def answer(question, ids):
    docs = "".join(f"\n[{by_id[i]['doc_id']}] {by_id[i]['text']}"
                   for i in ids)
    system = lantern.data.SYSTEM_PROMPT + (
        "\n\nHandbook passages:" + docs if ids else "")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": question}]
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=80,
                         do_sample=False)
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True)


hits = sum(q["passage_ids"][0] in top3(q) for q in qs)
print(f"gold passage in the TF-IDF top 3: {hits}/20")
for cond, pick in (("no passage", lambda q: []), ("top 3", top3),
                   ("gold passage", lambda q: q["passage_ids"])):
    found = tags = 0
    for q in qs:
        reply = answer(q["question"], pick(q))
        text = " ".join(reply.lower().split())
        found += all(f.lower() in text for f in q["facts"])
        tags += lantern.data.source_tag(reply) in q["doc_ids"]
    print(f"{cond:12}  facts {found:2}/20  right tag {tags:2}/20")
