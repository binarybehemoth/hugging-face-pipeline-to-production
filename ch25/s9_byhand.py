import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
texts = ["Where is my order?", "My parcel has not arrived.",
         "How do I wash a down jacket?"]
tokenizer = AutoTokenizer.from_pretrained(MODEL)
encoder = AutoModel.from_pretrained(MODEL)
batch = tokenizer(texts, padding=True, truncation=True,
                  max_length=256, return_tensors="pt")
with torch.no_grad():
    hidden = encoder(**batch).last_hidden_state
mask = batch["attention_mask"].unsqueeze(-1).float()
mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
by_hand = F.normalize(mean, dim=-1)

reference = SentenceTransformer(MODEL).encode(
    texts, convert_to_tensor=True)
print("hidden states:", tuple(hidden.shape), "| max difference"
      f" to encode: {(by_hand - reference).abs().max():.2e}")
cls = F.normalize(hidden[:, 0], dim=-1)
unmasked = F.normalize(hidden.mean(dim=1), dim=-1)
print("cosine to the CLS vector:",
      (by_hand * cls).sum(-1).numpy().round(3))
print("cosine without the mask: ",
      (by_hand * unmasked).sum(-1).numpy().round(3))
