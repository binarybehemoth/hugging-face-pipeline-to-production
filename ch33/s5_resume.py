from itertools import islice

from datasets import Dataset

rows = Dataset.from_dict({"pos": list(range(40))})
stream = lambda: rows.to_iterable_dataset(num_shards=4)
it = stream()
for i, row in enumerate(it):
    if i == 4:                        # after five rows
        state = it.state_dict()
        break
again = stream()
again.load_state_dict(state)
print("resumed:", [r["pos"] for r in islice(again, 5)])

mixed = stream().shuffle(seed=0, buffer_size=8)
before = [r["pos"] for r in islice(mixed, 10)]
state = mixed.state_dict()
after = stream().shuffle(seed=0, buffer_size=8)
after.load_state_dict(state)
rest = [r["pos"] for r in after]
lost = sorted(set(range(40)) - set(before) - set(rest))
print(f"shuffled: {len(before)} + {len(rest)} rows, lost {lost}")
