from huggingface_hub import HfApi

api = HfApi()
found = api.list_models(search="SmolLM2-360M-Instruct",
                        filter="gguf", sort="downloads", limit=4,
                        expand=["gguf"])   # fills only this field
for m in found:
    print(f"{m.id:46} {m.gguf['architecture']}",
          m.gguf["context_length"])
info = api.model_info("bartowski/SmolLM2-360M-Instruct-GGUF",
                      files_metadata=True)
mib = sorted(s.size // 2**20 for s in info.siblings
             if s.rfilename.endswith(".gguf"))
print(f"bartowski: {len(mib)} files, {mib[0]} to {mib[-1]} MiB,",
      f"{info.gguf['total']:,} parameters")
