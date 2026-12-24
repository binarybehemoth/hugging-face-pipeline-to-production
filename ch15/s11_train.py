import time
from pathlib import Path

from tokenizers import (Tokenizer, decoders, models, normalizers,
                        pre_tokenizers, trainers)
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import lantern

docs = [d["text"] for d in lantern.data.handbook()]


def batches(size=20):                     # lists of documents
    for i in range(0, len(docs), size):
        yield docs[i:i + size]


bpe = Tokenizer(models.BPE(unk_token=None))
bpe.normalizer = normalizers.NFC()
bpe.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False)
bpe.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=2000, min_frequency=2,
    special_tokens=["<|endoftext|>", "<|pad|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False)
start = time.perf_counter()
bpe.train_from_iterator(batches(), trainer, length=len(docs))
print(f"{bpe.get_vocab_size()} pieces in"
      f" {time.perf_counter() - start:.1f} s")

tok = PreTrainedTokenizerFast(tokenizer_object=bpe,
                              eos_token="<|endoftext|>",
                              pad_token="<|pad|>",
                              model_max_length=512)
folder = lantern.work("ch15/handbook-bpe")
files = tok.save_pretrained(folder)
print(type(tok).__name__, [Path(f).name for f in files])
mine = AutoTokenizer.from_pretrained(folder)
smol = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
words = sum(d["words"] for d in lantern.data.handbook())
for name, t in [("handbook BPE, 2,000", mine),
                ("SmolLM2, 49,152", smol)]:
    n = sum(len(ids) for ids in t(docs)["input_ids"])
    print(f"{name:20} {n / words:.2f} tokens per word")
new = smol.train_new_from_iterator(batches(), vocab_size=2000,
                                   show_progress=False)
print(type(new).__name__, len(new), "pieces; chat template kept:",
      new.chat_template is not None)
