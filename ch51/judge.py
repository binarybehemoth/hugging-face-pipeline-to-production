"""Chapter 51: scoring the shop assistant's replies.

style_and_content(replies, references, judge=None) -> dict
p_yes(model, tok, prompts, chat_template_kwargs=None) -> list
"""
import string
from collections import Counter

import torch

from lantern import data

STYLE_QUESTION = (
    "Rules for a support reply: at most 60 words; no greeting "
    "and no closing phrase; the answer first; amounts written "
    "like USD 5.95; the last line is the source tag alone, like "
    "[hb-007].\n\nReply:\n{reply}\n\n"
    "Does the reply follow every rule? Answer yes or no.")
FACT_QUESTION = (
    "Reference answer:\n{reference}\n\nReply:\n{reply}\n\n"
    "Does the reply state the same facts and numbers as the "
    "reference answer? Answer yes or no.")


@torch.no_grad()
def p_yes(model, tok, prompts, chat_template_kwargs=None):
    """P(yes) of the judge's first token, against P(no)."""
    kw = chat_template_kwargs or {"enable_thinking": False}
    yes = [tok(w)["input_ids"][0] for w in ("yes", " yes", "Yes")]
    no = [tok(w)["input_ids"][0] for w in ("no", " no", "No")]
    out = []
    for prompt in prompts:
        enc = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, return_tensors="pt",
            **kw).to(model.device)
        logits = model(**enc).logits[0, -1].float()
        gap = logits[yes].logsumexp(0) - logits[no].logsumexp(0)
        out.append(gap.sigmoid().item())   # yes / (yes + no)
    return out


RULES = ("short", "no_greeting", "answer_first", "amounts",
         "source_tag", "refusal")
ARTICLES = {"a", "an", "the"}


def words(text):
    """SQuAD normalization of a reply without its tag line."""
    lines = str(text).strip().splitlines()
    if data.source_tag(text) is not None:
        lines = lines[:-1]
    text = " ".join(lines).lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return [w for w in text.split() if w not in ARTICLES]


def token_f1(reply, reference):
    """F1 of the shared words, as SQuAD scores an answer."""
    got, want = words(reply), words(reference)
    same = sum((Counter(got) & Counter(want)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(got), same / len(want)
    return 2 * precision * recall / (precision + recall)


def style_and_content(replies, references, judge=None):
    """Shares over replies: the house rules, the right source tag,
    word overlap, refusals; judge=(model, tok) adds a judge."""
    n = len(replies)
    checks = [data.check_style(r) for r in replies]
    out = {"n": n, "style_ok": sum(c["ok"] for c in checks) / n}
    for rule in RULES:
        out[rule] = sum(c[rule] for c in checks) / n
    pairs = list(zip(replies, references))
    tag = data.source_tag
    out["tag_right"] = sum(tag(r) == tag(f) for r, f in pairs) / n
    out["token_f1"] = sum(token_f1(r, f) for r, f in pairs) / n
    out["refused"] = sum(r.strip() == data.REFUSAL
                         for r in replies) / n
    out["words"] = sum(len(r.split()) for r in replies) / n
    if judge is not None:              # uncalibrated: see 51.5
        asks = [FACT_QUESTION.format(reference=f, reply=r)
                for r, f in pairs]
        out["judge_same_facts"] = sum(p_yes(*judge, asks)) / n
    return out
