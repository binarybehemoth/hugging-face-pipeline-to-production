from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

gold = [["O", "B-ORDER", "O",
         "B-PRODUCT", "I-PRODUCT", "I-PRODUCT"]]
cut = [["O", "B-ORDER", "O", "B-PRODUCT", "I-PRODUCT", "O"]]
same = sum(g == p for g, p in zip(gold[0], cut[0]))
print(f"span cut short: entity F1 {f1_score(gold, cut):.2f},"
      f" token accuracy {same / 6:.3f}")
gold, bad = [["O", "B-ORDER", "O"]], [["O", "I-ORDER", "O"]]
print("I- without B-: default", f1_score(gold, bad), "strict",
      f1_score(gold, bad, mode="strict", scheme=IOB2))
