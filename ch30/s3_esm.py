"""30.3: ESM-2, a protein language model, through the ordinary classes."""
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, pipeline

from lantern import show

MODEL = "biohub/esm2_t6_8M_UR50D"
tok = AutoTokenizer.from_pretrained(MODEL)
mlm = AutoModelForMaskedLM.from_pretrained(MODEL,
                                           dtype=torch.float32)
show.say(" ".join(tok.convert_ids_to_tokens(range(33))))
INSULIN_B = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"    # UniProt P01308
fill = pipeline("fill-mask", model=mlm, tokenizer=tok, device=-1)
right = 0
for i, residue in enumerate(INSULIN_B):
    hidden = INSULIN_B[:i] + tok.mask_token + INSULIN_B[i + 1:]
    top = fill(hidden, top_k=1)[0]
    right += top["token_str"] == residue
    if i < 2:
        print("position %d: %s hidden, model says %s (%.2f)"
              % (i + 1, residue, top["token_str"], top["score"]))
print("right for %d of %d residues" % (right, len(INSULIN_B)))
