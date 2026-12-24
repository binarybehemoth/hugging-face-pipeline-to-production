from openai import OpenAI

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from ch57.load import load_test
from lantern import data, show, work

QUESTIONS = [                      # the eight questions of 56.4
    "How do I clean a down sleeping bag?",
    "What should I check before a winter hike?",
    "How do I waterproof hiking boots?",
    "How do I pick a tent for two people?",
    "What is a good first aid kit for a day hike?",
    "How do I store a camping stove?",
    "How should I layer clothes for skiing?",
    "How do I choose trekking poles?"]
bodies = [{"model": "lantern", "max_tokens": 64, "temperature": 0,
           "messages": [{"role": "user", "content": q}]}
          for q in QUESTIONS]
RUNS = [("assistant Q4_K_M, GPU", ensure_gguf(), 99),
        ("assistant Q4_K_M, CPU", ensure_gguf(), 0),
        ("1.7B Q4_K_M, GPU",
         work("ch53/smollm2-1.7b-q4_k_m.gguf"), 99)]

for label, path, layers in RUNS:
    with llama_server(path, gpu_layers=layers) as base:
        tok_s, p50 = [], []
        for n in (1, 8):                     # clients at once
            s = load_test(base + "/v1/chat/completions", bodies,
                          concurrency=n)
            tokens = sum(r["usage"]["completion_tokens"]
                         for r in s["replies"])
            tok_s.append(tokens / s["wall_s"])
            p50.append(s["p50_ms"] / 1000)
        print(f"{label:22}{tok_s[0]:4.0f} /{tok_s[1]:4.0f} tok/s,"
              f" median {p50[0]:.1f} / {p50[1]:.1f} s")
        if label == RUNS[0][0]:              # the assistant, GPU
            client = OpenAI(base_url=base + "/v1", api_key="none")
            chat = data.chats("test")[0]["messages"][:2]
            r = client.chat.completions.create(
                model="lantern", messages=chat, temperature=0,
                max_tokens=128)
            reply, t = r.choices[0].message.content, r.timings
            show.say(show.safe(reply))
            print("house style:", data.check_style(reply)["ok"],
                  f"| prompt {t['prompt_per_second']:.0f} tok/s,"
                  f" generation {t['predicted_per_second']:.0f}")
