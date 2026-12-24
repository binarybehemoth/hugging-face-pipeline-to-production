from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, PrinterCallback,
                          Trainer, TrainingArguments, set_seed)

import lantern
from ch36.build import chat_dataset
from ch44.lora import (encode_chat, replies, style_report,
                       test_chats)
from lantern import hw, show

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
hw.cap_gpu_memory()
tok, gen = (AutoTokenizer.from_pretrained(name) for _ in "ab")
tok.pad_token = gen.pad_token = "<|endoftext|>"  # gen: left pads
train = chat_dataset()["train"].select(range(320)).map(
    encode_chat, fn_kwargs={"tok": tok},
    remove_columns=["messages"])
prompts, refs = (part[:50] for part in test_chats())
args = TrainingArguments(
    output_dir=str(lantern.work("ch44/variants")), max_steps=40,
    per_device_train_batch_size=8, learning_rate=2e-4,
    lr_scheduler_type="cosine", warmup_steps=0.05,
    activation_checkpointing=True, save_strategy="no",
    report_to="none", disable_tqdm=True, seed=0)

variants = {"LoRA": {}, "DoRA": {"use_dora": True},
            "rsLoRA": {"use_rslora": True},
            "PiSSA": {"init_lora_weights": "pissa_niter_4",
                      "lora_alpha": 16}}
rows = []
for label, extra in variants.items():
    set_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto")
    settings = {"r": 16, "lora_alpha": 32, **extra}
    config = LoraConfig(task_type="CAUSAL_LM", lora_dropout=0.05,
                        target_modules="all-linear", **settings)
    with hw.Timer() as setup:
        model = get_peft_model(model, config)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=DataCollatorForSeq2Seq(tok))
    trainer.remove_callback(PrinterCallback)
    with hw.peak() as p:
        loss = trainer.train().training_loss
    style = style_report(replies(model, gen, prompts), refs)
    trainable = model.get_nb_trainable_parameters()[0]
    rows.append([label, f"{trainable:,}", setup.seconds,
                 p.seconds / 40, f"{p.gpu_mb:,.0f}", loss,
                 style["house style"]])
show.table(rows, floats=2, align="lrrrrrr",
           headers=["variant", "trainable", "setup s", "s/step",
                    "peak MB", "loss", "style"])
