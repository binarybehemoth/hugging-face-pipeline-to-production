from transformers import AutoModel

repos = ["hf-internal-testing/tiny-random-bert",
         "hf-internal-testing/tiny-random-gpt2",
         "hf-internal-testing/tiny-random-LlamaForCausalLM",
         "hf-internal-testing/tiny-random-vit"]
for repo in repos:
    model = AutoModel.from_pretrained(repo)
    n = sum(p.numel() for p in model.parameters())
    print(f"{model.config.model_type:6} {type(model).__name__:10}"
          f" {n:>9,} parameters")
