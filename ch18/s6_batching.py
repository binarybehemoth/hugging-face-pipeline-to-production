from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, hw

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
ask = "Reply to this customer in one sentence: "
chats = [[{"role": "user", "content": ask + t["text"]}]
         for t in data.tickets("test")[:16]]
warm = tok.apply_chat_template(chats[0], return_tensors="pt",
                               add_generation_prompt=True)
model.generate(**warm.to(model.device), max_new_tokens=2)

for size in (1, 4, 16):
    with hw.peak() as p:
        for i in range(0, len(chats), size):
            enc = tok.apply_chat_template(
                chats[i:i + size], add_generation_prompt=True,
                padding=True, return_tensors="pt")
            model.generate(**enc.to(model.device),
                           max_new_tokens=40, do_sample=False)
    print(f"batch {size:2}: 16 replies in {p.seconds:4.1f} s,"
          f" peak {p.gpu_mb:.0f} MB")
