import random

from huggingface_hub import hf_hub_download

old = open(hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
                           "tokenizer.json"), "rb").read()
new = b'{"note": "v2"}' + old            # 14 bytes put in front
random.seed(0)
GEAR = [random.getrandbits(32) for _ in range(256)]


def fixed(data):
    return [data[i:i + 4096] for i in range(0, len(data), 4096)]


def by_content(data):
    cuts, h = [0], 0
    for i, byte in enumerate(data):
        h = ((h << 1) + GEAR[byte]) & 0xFFFFFFFF   # rolling hash
        if h & 4095 == 0 and i + 1 - cuts[-1] >= 512:
            cuts.append(i + 1)                     # cut here
            h = 0
    return [data[a:b] for a, b in zip(cuts, cuts[1:] + [None])]


for cut in (fixed, by_content):
    stored, parts = set(cut(old)), cut(new)
    same = sum(len(c) for c in parts if c in stored)
    print(f"{cut.__name__:10}  {len(parts)} chunks,"
          f" {same / len(new):.1%} already stored")
