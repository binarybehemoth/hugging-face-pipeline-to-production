import datasets
from datasets import Dataset, concatenate_datasets, interleave_datasets

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

a = Dataset.from_dict({"src": list("aaaaaa")})
b = Dataset.from_dict({"src": list("bb")})
print("concatenated                      ",
      "".join(concatenate_datasets([a, b])["src"]))
for stop in ("first_exhausted", "all_exhausted",
             "all_exhausted_without_replacement"):
    mix = interleave_datasets([a, b], stopping_strategy=stop)
    print(f"{stop:34}", "".join(mix["src"]))
