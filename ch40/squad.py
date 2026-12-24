"""Chapter 40: SQuAD questions cut into windows for a reader."""
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased"
MAX_LEN, STRIDE = 384, 128
tok = AutoTokenizer.from_pretrained(MODEL_ID)


def subsets(n_train=3000, n_eval=500):
    """Shuffled subsets of SQuAD's train and validation splits."""
    squad = load_dataset("rajpurkar/squad")
    train = squad["train"].shuffle(seed=0)
    val = squad["validation"].shuffle(seed=0)
    return train.select(range(n_train)), val.select(range(n_eval))


def windows(batch):
    """Question + context, cut into overlapping windows."""
    return tok([q.strip() for q in batch["question"]],
               batch["context"], truncation="only_second",
               max_length=MAX_LEN, stride=STRIDE,
               return_overflowing_tokens=True,
               return_offsets_mapping=True)


def train_windows(batch):
    """Windows labeled with the answer's first and last token."""
    enc = windows(batch)
    owner = enc["overflow_to_sample_mapping"]   # window -> row
    starts, ends = [], []
    for i, off in enumerate(enc["offset_mapping"]):
        answer = batch["answers"][owner[i]]
        a0 = answer["answer_start"][0]          # characters
        a1 = a0 + len(answer["text"][0])
        ctx = [k for k, s in enumerate(enc.sequence_ids(i))
               if s == 1]                       # context tokens
        if off[ctx[0]][0] > a0 or off[ctx[-1]][1] < a1:
            starts.append(0)           # not in this window: [CLS]
            ends.append(0)
        else:
            starts.append(next(k for k in ctx if off[k][1] > a0))
            ends.append(max(k for k in ctx if off[k][0] < a1))
    enc["start_positions"], enc["end_positions"] = starts, ends
    del enc["offset_mapping"], enc["overflow_to_sample_mapping"]
    return enc


def eval_windows(batch):
    """Windows that keep their question id and context offsets."""
    enc = windows(batch)
    owner = enc.pop("overflow_to_sample_mapping")
    enc["example_id"] = [batch["id"][j] for j in owner]
    enc["offset_mapping"] = [      # None outside the context
        [o if s == 1 else None
         for o, s in zip(offs, enc.sequence_ids(i))]
        for i, offs in enumerate(enc["offset_mapping"])]
    return enc
