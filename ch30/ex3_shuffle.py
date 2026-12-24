"""Answer 3: two more chains, each beside a shuffled copy of itself."""
import random

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "biohub/esm2_t6_8M_UR50D"
tok = AutoTokenizer.from_pretrained(MODEL)
esm = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
LYSOZYME = ("KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRST"
            "DYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQ"
            "GIRAWVAWRNRCQNRDVRQYVQGCGV")
GLUCAGON = "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"
UBIQUITIN = ("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQ"
             "LEDGRTLSDYNIQKESTLHLVLRLRGG")


def shuffled(seq, seed):
    letters = list(seq)
    random.Random(seed).shuffle(letters)
    return "".join(letters)


names = ["lysozyme", "lysozyme shuffled", "glucagon",
         "glucagon shuffled", "ubiquitin"]
seqs = [LYSOZYME, shuffled(LYSOZYME, 0), GLUCAGON,
        shuffled(GLUCAGON, 1), UBIQUITIN]
batch = tok(seqs, padding=True, return_tensors="pt")
with torch.no_grad():
    states = esm(**batch).last_hidden_state
keep = batch["attention_mask"].unsqueeze(-1).float()
emb = torch.nn.functional.normalize((states * keep).sum(1) / keep.sum(1),
                                    dim=-1)
for i in (0, 2):
    print(names[i])
    for name, score in zip(names, (emb @ emb[i]).tolist()):
        print("  %6.3f  %s" % (score, name))
