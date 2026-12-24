import torch
from peft import get_peft_model, prepare_model_for_kbit_training

from ch44.lora import lora_config
from ch45.qlora import load_4bit
from lantern import hw, show


def gpu():
    return torch.cuda.memory_allocated() / 2**20


hw.cap_gpu_memory()                  # raise instead of spilling
model, tok = load_4bit()             # the loading of 45.3
rows = [["4-bit weights (NF4)", gpu(), ""]]
model = prepare_model_for_kbit_training(model)
rows.append(["after preparation", gpu(), ""])
emb = model.model.embed_tokens.weight
print(f"embeddings {emb.dtype}, trainable {emb.requires_grad};"
      f" checkpointing {model.is_activation_checkpointing}")
model = get_peft_model(model, lora_config(r=16))
model.train()                        # checkpointing needs it
trainable, total = model.get_nb_trainable_parameters()
print(f"LoRA: {trainable:,} trainable of {total:,} numbers")
rows.append(["+ LoRA weights (float32)", gpu(), ""])


def step(model, opt, batch):         # random tokens, 256 per row
    x = torch.randint(100, 40000, (batch, 256),
                      device=model.device)
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


opt = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=1e-4)
step(model, opt, 1)                  # creates the AdamW state
rows.append(["+ AdamW state", gpu(), ""])
for batch in (1, 2, 4):
    step(model, opt, batch)          # warm-up at this shape
    with hw.peak() as p:
        step(model, opt, batch)
    rows.append([f"peak of a step, {batch} x 256", p.gpu_mb,
                 f"{p.seconds:.1f} s"])
show.table(rows, headers=["stage", "GPU MB", "step"], floats=0)
