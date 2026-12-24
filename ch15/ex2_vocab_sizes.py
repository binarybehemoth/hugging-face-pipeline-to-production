from tokenizers import Tokenizer, decoders, models, trainers
from tokenizers import pre_tokenizers

import lantern

docs = [d["text"] for d in lantern.data.handbook()]
words = sum(d["words"] for d in lantern.data.handbook())
for size in (500, 2000, 8000):
    bpe = Tokenizer(models.BPE(unk_token=None))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False)
    bpe.train_from_iterator(docs, trainer)
    n = sum(len(e.ids) for e in bpe.encode_batch(docs))
    got = bpe.get_vocab_size()
    print(f"{size:5} requested, {got:5} pieces:"
          f" {n / words:.2f} tokens per word")
