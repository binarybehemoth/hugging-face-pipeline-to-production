import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")
ds = ds.add_column("pos", range(len(ds)))      # row positions
it = ds.to_iterable_dataset(num_shards=8)
short = (it.map(lambda r: {"n": len(r["text"])})
           .filter(lambda r: r["n"] < 40))
print("features after map:", short.features)
print("take(4):", [r["pos"] for r in short.take(4)])

for shards, inputs in [(1, 10), (8, 10), (8, 1)]:
    mixed = ds.to_iterable_dataset(num_shards=shards).shuffle(
        seed=0, buffer_size=100, max_buffer_input_shards=inputs)
    pos = [r["pos"] for r in mixed.take(200)]
    print(f"{shards} shard(s), {inputs:2} inputs: first 200 rows"
          f" from {min(pos):,} to {max(pos):,}")
