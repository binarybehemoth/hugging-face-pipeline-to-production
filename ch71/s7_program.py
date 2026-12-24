"""Companion of 71.7 (not printed; one row of the design table):
the program picks the tools (look_up), puts their results into the
system prompt as JSON, and the tuned 1.7B writes the reply."""
import json

from openai import OpenAI

import lantern
from assistant_app import TOOLS, look_up
from ch57.llama import llama_server
from ch63.desk import score
from lantern import data

gguf = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
with llama_server(gguf, port=21713) as base:
    client = OpenAI(base_url=base + "/v1", api_key="none")

    def writes(question):
        facts = {k: v for k, v in look_up(question).items()
                 if k in TOOLS}
        system = (data.TOOL_SYSTEM_PROMPT + "\nResults of the"
                  " shop's tools (JSON):\n" + json.dumps(facts))
        r = client.chat.completions.create(
            model="lantern", temperature=0, max_tokens=96,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}])
        return r.choices[0].message.content.strip()

    r = score(writes)
print(f"{r['right']}/{r['total']} right in {r['seconds']:.0f} s")
for row in r["rows"]:
    print(row["task"], row["ok"], repr(row["answer"][:150]))
