from lantern import data, show


def grams(text, n=8):
    """The set of n-word sequences of a text, lower-cased."""
    w = text.lower().split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


seen = set()                   # every 8-gram of the train chats
for chat in data.chats("train"):
    for m in chat["messages"][1:]:        # skip the system prompt
        seen |= grams(m["content"])
test = {c["id"]: c["messages"] for c in data.chats("test")}
for role in ("user", "assistant"):
    shares = {}
    for cid, msgs in test.items():
        text = next(m["content"] for m in msgs
                    if m["role"] == role)
        g = grams(text)
        shares[cid] = (len(g & seen) / max(len(g), 1), text)
    hits = sorted((s, c) for c, (s, _) in shares.items() if s)
    print(f"{role}: {len(hits)} of 100 share an 8-gram"
          " with train")
    if hits:
        share, cid = hits[-1]
        show.say(f"most: {cid}, {share:.0%} of its 8-grams: "
                 + shares[cid][1].replace("\n", " "), indent="  ")
