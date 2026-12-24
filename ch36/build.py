"""The shop's fine-tuning datasets in the shapes TRL accepts."""
from datasets import (Dataset, DatasetDict, Features, Json, List,
                      load_dataset)
from transformers.utils import get_json_schema

from lantern import data

SPLITS = ("train", "validation", "test")


def chat_dataset() -> DatasetDict:
    """1,000 / 100 / 100 conversations, one column: messages."""
    files = {s: str(data.path(f"chats/{s}.jsonl"))
             for s in SPLITS}
    ds = load_dataset("json", data_files=files)
    return ds.select_columns(["messages"])


def _turn(text: str) -> list[dict]:
    return [{"role": "assistant", "content": text}]


def preference_dataset() -> DatasetDict:
    """360 / 40 rows: prompt, chosen, rejected, as messages."""
    path = str(data.path("preferences.jsonl"))
    ds = load_dataset("json", data_files=path, split="train")
    ds = ds.map(lambda r: {"chosen": _turn(r["chosen"]),
                           "rejected": _turn(r["rejected"])},
                remove_columns=["id", "why"])
    return ds.train_test_split(test_size=40, seed=0)


def tool_dataset() -> DatasetDict:
    """200 / 40 conversations with tool calls, and the tools."""
    tools = [get_json_schema(f) for f in data.TOOLS]
    rows = [{"messages": r["messages"], "tools": tools}
            for r in data.tool_calls()]
    types = Features({"messages": List(Json()),
                      "tools": List(Json())})
    ds = Dataset.from_list(rows, features=types)
    return ds.train_test_split(test_size=40, seed=0)


if __name__ == "__main__":
    import datasets
    from lantern import show
    datasets.disable_progress_bars()
    rows = []
    for make in (chat_dataset, preference_dataset, tool_dataset):
        dd = make()
        sizes = "/".join(str(len(part)) for part in dd.values())
        names = ", ".join(dd["train"].column_names)
        rows.append({"function": make.__name__, "splits": sizes,
                     "columns": names})
    show.table(rows)
