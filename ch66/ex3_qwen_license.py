from huggingface_hub import ModelCard, try_to_load_from_cache

repo = "Qwen/Qwen3-0.6B"
card = ModelCard.load(try_to_load_from_cache(repo, "README.md")).data
print("license:", card.license, "| link:", card.get("license_link"))
text = open(try_to_load_from_cache(repo, "LICENSE"),
            encoding="utf-8").read()
print(text.splitlines()[1].strip())
start = text.index("4. Redistribution")
end = text.index("5. Submission of Contributions")
for line in text[start:end].splitlines():
    line = line.strip()
    if line.startswith(("4.", "(a)", "(b)", "(c)", "(d)")):
        print(line[:66])
print("trademarks:", "6. Trademarks" in text)
