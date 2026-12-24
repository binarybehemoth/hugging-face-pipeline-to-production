"""30.3: one vector per protein, and what mean pooling does not see."""
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "biohub/esm2_t6_8M_UR50D"
tok = AutoTokenizer.from_pretrained(MODEL)
esm = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
seqs = {
    "insulin B, human": "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    "insulin B, pig": "FVNQHLCGSHLVEALYLVCGERGFFYTPKA",
    "insulin A, human": "GIVEQCCTSICSLYQLENYCN",
    "ubiquitin, human": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQD"
                        "KEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKE"
                        "STLHLVLRLRGG",
    "insulin B, shuffled": "LGFHTCVKEYVFSGLQNPFRYHLCLGEAVT",
}
batch = tok(list(seqs.values()), padding=True, return_tensors="pt")
with torch.no_grad():
    states = esm(**batch).last_hidden_state
keep = batch["attention_mask"].unsqueeze(-1).float()
pooled = (states * keep).sum(1) / keep.sum(1)
emb = torch.nn.functional.normalize(pooled, dim=-1)
print("residue vectors", tuple(states.shape),
      "-> one per sequence", tuple(emb.shape))
for name, score in zip(seqs, (emb @ emb[0]).tolist()):
    print("%6.3f  %s" % (score, name))
