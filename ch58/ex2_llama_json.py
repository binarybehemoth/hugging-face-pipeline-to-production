from typing import Literal

from huggingface_hub import InferenceClient, hf_hub_download
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from ch53.gguf import served
from lantern import data
from s5_tools import TICKET, fields

class Ticket(BaseModel):
    intent: Literal[data.LABELS]
    order_id: str

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
                       "smollm2-360m-instruct-q8_0.gguf")
texts = ["Cancel LL-48213 before it ships.",
         "My tent pole snapped. Order LL-48216."]
# -dev none keeps the Vulkan build on the CPU
with served(path, port=21584, ngl=0, args=("-dev", "none")) as url:
    hf = InferenceClient(base_url=url)
    oai = OpenAI(base_url=url + "/v1", api_key="not-needed")
    for text in texts:
        a = fields(hf, "smollm2", text, max_tokens=80, temperature=0)
        b = oai.chat.completions.create(
            model="smollm2", response_format=TICKET, max_tokens=80,
            temperature=0, messages=[{"role": "user", "content": text}])
        for name, out in (("InferenceClient", a), ("OpenAI", b)):
            reply = out.choices[0].message.content
            try:
                ticket = Ticket.model_validate_json(reply)
                print(f"{name:15} valid: {ticket}")
            except ValidationError:
                print(f"{name:15} INVALID: {reply[:60]}")
