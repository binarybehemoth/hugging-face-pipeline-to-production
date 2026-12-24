from transformers import AutoModel, AutoTokenizer

import lantern

REPO = "hf-internal-testing/tiny-random-bert"
cache = lantern.work("ch09/cache/hub")
AutoTokenizer.from_pretrained(REPO, cache_dir=cache)
AutoModel.from_pretrained(REPO, cache_dir=cache)

folder = cache / "models--hf-internal-testing--tiny-random-bert"
commit = (folder / "refs" / "main").read_text()
for path in sorted(folder.rglob("*")):
    if path.is_dir() and any(path.iterdir()):
        continue                  # print files and empty folders
    name = path.relative_to(folder).as_posix()
    name = name.replace(commit, commit[:8] + "..")
    if path.is_dir():
        print(f"{name + '/':44} {'(empty)':>9}")
    else:
        kind = "link" if path.is_symlink() else "file"
        print(f"{name:44} {path.stat().st_size:>9,}  {kind}")
