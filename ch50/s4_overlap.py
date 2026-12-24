import sacrebleu
from rouge_score import rouge_scorer

ref = ("You can return an unused tent within 30 days of delivery"
       " for a full refund.")
cands = {"wrong number": ref.replace("30 days", "14 days"),
         "right, reworded": "Unused tents may be sent back up to"
         " a month after they arrive; we refund the whole price.",
         "copy": ref}
rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                 use_stemmer=True)
print(f"{'candidate':16}   R-1   R-2   R-L   BLEU   chrF")
for name, hyp in cands.items():
    r = rouge.score(ref, hyp)                 # reference first
    bleu = sacrebleu.sentence_bleu(hyp, [ref]).score
    chrf = sacrebleu.sentence_chrf(hyp, [ref]).score
    print(f"{name:16}", *(f"{r[k].fmeasure:5.2f}" for k in r),
          f"{bleu:6.1f} {chrf:6.1f}")
metric = sacrebleu.BLEU()
corpus = metric.corpus_score(list(cands.values()), [[ref] * 3])
print(f"corpus BLEU {corpus.score:.1f}")
print(metric.get_signature())
