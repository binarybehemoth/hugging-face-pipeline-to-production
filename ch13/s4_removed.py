import unicodedata

from transformers import pipeline

from lantern import data, show


def ascii_text(s):
    return unicodedata.normalize("NFKD", s).encode(
        "ascii", "ignore").decode()


policy = next(p["text"] for p in data.passages()
              if p["id"] == "hb-007#4").split("\n", 1)[1]
tasks = {"summary": "Summarize in one sentence:\n\n" + policy,
         "answer": policy + "\n\nAnswer in one short sentence:"
                   " can express go to a PO box?",
         "French": "Translate into French: Your order has shipped"
                   " and will arrive on Friday."}
no_think = {"enable_thinking": False}
for repo in ("HuggingFaceTB/SmolLM2-360M-Instruct",
             "Qwen/Qwen3-0.6B"):
    chat = pipeline("text-generation", model=repo)
    show.rule(repo.split("/")[1])
    for name, prompt in tasks.items():
        o = chat([{"role": "user", "content": prompt}],
                 max_new_tokens=60, do_sample=False,
                 return_full_text=False,
                 tokenizer_encode_kwargs=no_think)
        show.say(f"{name}: " + ascii_text(o[0]["generated_text"]))
