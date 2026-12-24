from transformers import AutoTokenizer

from ch16.shop_chat import CHAT

for repo in ["HuggingFaceTB/SmolLM2-360M-Instruct",
             "hf-internal-testing/tiny-random-LlamaForCausalLM",
             "microsoft/Phi-4-mini-instruct",
             "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]:
    tok = AutoTokenizer.from_pretrained(repo)
    text = tok.apply_chat_template(CHAT, tokenize=False,
                                   add_generation_prompt=True)
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    name = repo.split("/")[1].removesuffix("ForCausalLM")
    size = len(tok.chat_template)
    print(f"{name:24} {size:5} chars, {n} tokens")
    print("  ..." + repr(text[-52:]))
