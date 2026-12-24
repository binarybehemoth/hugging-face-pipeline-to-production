"""Answer to exercise 44.4: bfloat16 adapter weights, 40 steps."""
import torch
from peft import get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, PrinterCallback,
                          Trainer, TrainingArguments, set_seed)

import lantern
from ch36.build import chat_dataset
from ch44.lora import (MODEL_ID, encode_chat, lora_config, replies,
                       style_report, test_chats)
from lantern import hw, show

hw.cap_gpu_memory()
tok, gen = (AutoTokenizer.from_pretrained(MODEL_ID) for _ in "ab")
tok.pad_token = gen.pad_token = "<|endoftext|>"
train = chat_dataset()["train"].select(range(320)).map(
    encode_chat, fn_kwargs={"tok": tok},
    remove_columns=["messages"])
prompts, refs = (part[:50] for part in test_chats())
rows = []
for autocast, ckpt in ((True, True), (False, True), (False, False)):
    set_seed(0)
    hw.free()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto")
    model = get_peft_model(model, lora_config(16),
                           autocast_adapter_dtype=autocast)
    dtype = next(p.dtype for n, p in model.named_parameters()
                 if "lora_A" in n)
    args = TrainingArguments(
        output_dir=str(lantern.work("ch44/ex4")), max_steps=40,
        per_device_train_batch_size=8, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_steps=0.05,
        activation_checkpointing=ckpt, save_strategy="no",
        report_to="none", disable_tqdm=True, seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=DataCollatorForSeq2Seq(tok))
    trainer.remove_callback(PrinterCallback)
    try:
        with hw.peak() as p:
            loss = trainer.train().training_loss
        style = style_report(replies(model, gen, prompts), refs)
        rows.append([str(dtype)[6:], ckpt, round(p.seconds / 40, 2),
                     round(p.gpu_mb), round(loss, 3),
                     style["house style"]])
    except torch.OutOfMemoryError:
        rows.append([str(dtype)[6:], ckpt, "OOM", "", "", ""])
    del model, trainer
show.table(rows, floats=2, headers=["adapter", "checkpointing",
                                    "s/step", "peak MB", "loss",
                                    "style"])
