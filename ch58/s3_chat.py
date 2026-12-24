from huggingface_hub import InferenceClient

from lantern import data

ask = [{"role": "system", "content": data.SYSTEM_PROMPT},
       {"role": "user", "content": "Can I return worn boots?"}]
client = InferenceClient()          # the token of `hf auth login`
reply = client.chat.completions.create(
    model="openai/gpt-oss-120b", messages=ask, max_tokens=400,
    extra_body={"reasoning_effort": "low"})
print(reply.choices[0].message.content)
print(reply.usage)
