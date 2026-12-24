from huggingface_hub import ModelCard

from ch74.release import PLAN, build
from lantern import show

for item in PLAN:
    folder = build(item)          # files, card, validate()
    sizes = [f.stat().st_size for f in folder.rglob("*")
             if f.is_file()]
    meta = ModelCard.load(folder / "README.md").data
    print(f"{item['name']:23}{len(sizes):2} files"
          f"{show.size(sum(sizes)):>8}  {meta.library_name}")
    print(f"  {meta.base_model_relation} of {meta.base_model}")
print("5 folders, 5 valid cards")
