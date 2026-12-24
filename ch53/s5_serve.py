import httpx
from huggingface_hub import hf_hub_download

from ch53.gguf import served
from lantern import show

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
                       "smollm2-360m-instruct-q8_0.gguf")
ask = "How should I dry a wet tent before storing it?"
with served(path, port=21530, ngl=99) as url:
    r = httpx.post(url + "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": ask}],
        "temperature": 0, "max_tokens": 64}, timeout=120).json()
show.say(show.safe(r["choices"][0]["message"]["content"]))
u, t = r["usage"], r["timings"]
print(f"{u['prompt_tokens']} prompt tokens at",
      f"{t['prompt_per_second']:.0f}/s;",
      f"{u['completion_tokens']} generated at",
      f"{t['predicted_per_second']:.0f}/s")
