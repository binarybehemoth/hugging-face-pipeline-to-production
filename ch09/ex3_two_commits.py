from huggingface_hub import HfApi, hf_hub_download, scan_cache_dir
from huggingface_hub.file_download import are_symlinks_supported

import lantern

T = "hf-internal-testing/tiny-random-bert"
OLD = "8fc97e155588266e09c9f37d4a9608e1a65a279e"
cache = lantern.work("ch09/cache/two")
api = HfApi(token=False)
for rev in ["main", OLD]:
    hf_hub_download(T, "config.json", revision=rev, cache_dir=cache)
    blob = api.get_paths_info(T, ["config.json"], revision=rev)[0]
    print(f"{rev[:8]:8} config.json on the Hub: blob {blob.blob_id[:10]}")

info = scan_cache_dir(cache)
repo = next(iter(info.repos))
print("symbolic links:", are_symlinks_supported(cache))
for rev in sorted(repo.revisions, key=lambda r: r.commit_hash):
    f = next(iter(rev.files))
    print(rev.commit_hash[:8], f.size_on_disk, "bytes,",
          "stored in the snapshot itself:", f.blob_path == f.file_path)
print("repo size on disk:", repo.size_on_disk, "bytes")
