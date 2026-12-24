import json

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch25.index import ensure_index, search
from lantern import data, hw, show

ASK = ("You write test questions for the support team of Larch "
       "& Lantern, an outdoor gear shop. Read the handbook "
       "passage and write ONE question a customer could ask that "
       "the passage answers. Write it as the customer would, in "
       "one sentence, without quoting the passage. Reply with "
       "the question only.")
passages = data.passages()                       # 416
chats = [[{"role": "system", "content": ASK},
          {"role": "user", "content": p["text"]}]
         for p in passages]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B",
                                    padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",
                                             device_map="auto")
replies = []
with hw.peak() as peak:
    for s in range(0, len(chats), 16):
        enc = tok.apply_chat_template(
            chats[s:s + 16], add_generation_prompt=True,
            padding=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=48,
                             do_sample=False)
        new = out[:, enc["input_ids"].shape[1]:]
        replies += tok.batch_decode(new, skip_special_tokens=True)
print(len(replies), "replies,", peak)

kept, seen = [], set()
dropped = {"no question mark": 0, "duplicate": 0}
for p, reply in zip(passages, replies):
    q = reply.strip().split("\n")[0].strip('" ')
    if not q.endswith("?"):
        dropped["no question mark"] += 1
        if dropped["no question mark"] == 1:
            show.say("dropped: " + show.cut(show.safe(q), 56))
    elif q.lower() in seen:
        dropped["duplicate"] += 1
    else:
        seen.add(q.lower())
        kept.append({"anchor": q, "positive": p["text"],
                     "pid": p["id"]})
print(dropped, "->", len(kept), "kept")
for r in kept[1:3]:
    show.say(r["pid"] + ": " + show.safe(r["anchor"]))

base = SentenceTransformer("BAAI/bge-small-en-v1.5")
ids, matrix = ensure_index("BAAI/bge-small-en-v1.5")   # Ch. 25
vecs = base.encode_query([r["anchor"] for r in kept],
                         normalize_embeddings=True)
for r, hits in zip(kept, search(vecs, matrix, ids, k=5)):
    r["round_trip"] = r["pid"] in [i for i, _ in hits]
gold = {i for q in data.questions() for i in q["passage_ids"]}
print("round trip kept:", sum(r["round_trip"] for r in kept),
      "| on gold passages:", sum(r["pid"] in gold for r in kept))
lantern.work("ch70/synthetic.jsonl").write_text(
    "\n".join(json.dumps(r) for r in kept), encoding="utf-8")
