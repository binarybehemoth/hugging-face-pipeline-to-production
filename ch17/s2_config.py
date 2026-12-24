from transformers import GenerationConfig

from lantern import show

print(repr(GenerationConfig()).strip())      # nothing is set
for repo in ("HuggingFaceTB/SmolLM2-135M-Instruct",
             "Qwen/Qwen3-0.6B"):
    cfg = GenerationConfig.from_pretrained(repo)  # one JSON file
    print(repo, "->", cfg.get_generation_mode().name)
    show.say(cfg.to_diff_dict(), indent="  ")
