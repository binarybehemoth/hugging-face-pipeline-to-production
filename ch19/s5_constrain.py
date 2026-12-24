from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data

LABELS = list(lantern.data.LABELS)
test = lantern.data.tickets("test")
tickets = ([t for t in test if t["order_id"]][:15]
           + [t for t in test if not t["order_id"]][:15])
SYSTEM = ("You route customer messages of an outdoor gear shop. "
          "Reply with exactly one label from this list and "
          "nothing else: " + ", ".join(LABELS) + ".")


def allowed(batch_id, ids):          # walk a trie of label ids
    done = ids[start:].tolist()
    nxt = {s[len(done)] for s in seqs
           if s[:len(done)] == done and len(s) > len(done)}
    return sorted(nxt | ({eos} if done in seqs else set()))


def route(text, **kw):
    global start
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": text}]
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to(model.device)
    start = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                         **kw)
    return tok.decode(out[0, start:], skip_special_tokens=True)


for repo in ("Qwen/Qwen3-0.6B",
             "HuggingFaceTB/SmolLM2-360M-Instruct"):
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto")
    seqs = [tok.encode(lab, add_special_tokens=False)
            for lab in LABELS]
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    counts = []
    for kw in ({}, {"prefix_allowed_tokens_fn": allowed}):
        labels = [route(t["text"], **kw).strip() for t in tickets]
        counts.append((sum(lab in LABELS for lab in labels),
                       sum(lab == t["label"]
                           for lab, t in zip(labels, tickets))))
    print(f"{repo.split('/')[1]}: label tokens",
          [len(s) for s in seqs], "\n  valid, right of 30: free",
          counts[0], "constrained", counts[1])
