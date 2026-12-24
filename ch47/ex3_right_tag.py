"""Exercise 3: a reward for the RIGHT source tag, from a dataset column."""
from lantern import data


def right_tag_reward(completions, source, **kwargs):
    """1.0 when the reply's tag names the gold passage's document."""
    return [1.0 if data.source_tag(c[0]["content"])
            == s.split("#")[0] else 0.0
            for c, s in zip(completions, source)]


if __name__ == "__main__":
    chat = next(c for c in data.chats("train") if c["kind"] == "answer")
    gold = chat["messages"][-1]["content"]
    texts = [gold, gold.rsplit("[", 1)[0] + "[hb-999]",
             "Yes.\n[" + chat["source"].split("#")[0] + "]"]
    turns = [[{"role": "assistant", "content": t}] for t in texts]
    print("source column:", chat["source"])
    print(right_tag_reward(turns, [chat["source"]] * 3))
