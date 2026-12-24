from lantern import data, show

RULES = ("short", "no_greeting", "answer_first", "amounts",
         "source_tag")


def style_reward(completions, **kwargs) -> list[float]:
    """Share of five house rules kept, plus 1.0 if all hold."""
    scores = []
    for completion in completions:   # chat prompts: message lists
        style = data.check_style(completion[0]["content"])
        kept = sum(style[rule] for rule in RULES) / len(RULES)
        scores.append(kept + (1.0 if style["ok"] else 0.0))
    return scores


if __name__ == "__main__":
    pairs = data.preferences()       # 400 pairs, 5 faults x 80
    texts = {"chosen": pairs[0]["chosen"]}
    for pair in pairs:               # one rejected per fault
        texts.setdefault("rejected: " + pair["why"],
                         pair["rejected"])
    texts["'Yes.' and a tag"] = "Yes.\n[hb-001]"
    turns = [[{"role": "assistant", "content": t}]
             for t in texts.values()]
    show.table(zip(texts, style_reward(turns)), floats=2,
               headers=["reply", "reward"])
