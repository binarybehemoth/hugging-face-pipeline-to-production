"""Chapter 44: a LoRA adapter for SmolLM2-360M-Instruct."""
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from rouge_score import rouge_scorer
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, PrinterCallback,
                          Trainer, TrainingArguments, set_seed)

import lantern
from ch36.build import chat_dataset
from lantern import data

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"


def lora_config(r=16) -> LoraConfig:
    """LoRA on every linear layer, alpha = 2r."""
    return LoraConfig(task_type="CAUSAL_LM", r=r,
                      lora_alpha=2 * r, lora_dropout=0.05,
                      target_modules="all-linear")


def encode_chat(row, tok) -> dict:
    """Token ids of a chat; labels only on the last reply."""
    msgs = row["messages"]
    full = tok.apply_chat_template(msgs)
    prompt = tok.apply_chat_template(msgs[:-1],
                                     add_generation_prompt=True)
    ids, n = full["input_ids"], len(prompt["input_ids"])
    assert ids[:n] == prompt["input_ids"], "template mismatch"
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * n + ids[n:]}


def train_adapter(out_dir=None, epochs=1, batch_size=8,
                  learning_rate=2e-4, r=16, seed=0) -> Path:
    """Train a LoRA adapter on the shop's chats and save it."""
    out_dir = Path(out_dir or lantern.work("ch44/lora-360m"))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = "<|endoftext|>"     # padding is not the end
    train = chat_dataset()["train"].map(
        encode_chat, fn_kwargs={"tok": tok},
        remove_columns=["messages"])
    set_seed(seed)                      # before A is drawn
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto")    # bfloat16 weights
    model = get_peft_model(model, lora_config(r))
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate, lr_scheduler_type="cosine",
        warmup_steps=0.05, activation_checkpointing=True,
        logging_steps=25, save_strategy="no", report_to="none",
        disable_tqdm=True, seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=DataCollatorForSeq2Seq(tok))
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    model.save_pretrained(out_dir)      # the adapter only
    trainer.save_state()                # trainer_state.json
    return out_dir


def ensure_adapter() -> Path:
    """The adapter's folder; trains it if it is missing."""
    out_dir = lantern.work("ch44/lora-360m")
    if not (out_dir / "adapter_config.json").exists():
        print("building ch44/lora-360m: about 6 minutes on a"
              " 4 GB GPU")
        train_adapter(out_dir)
    return out_dir


@torch.no_grad()
def replies(model, tok, prompts, max_new_tokens=96,
            batch_size=16) -> list[str]:
    """Greedy replies to chat prompts, in left-padded batches."""
    tok.padding_side = "left"           # new tokens on the right
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok.apply_chat_template(
            prompts[i:i + batch_size], add_generation_prompt=True,
            padding=True, return_tensors="pt").to(model.device)
        ids = model.generate(**enc, do_sample=False,
                             max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id)
        new = ids[:, enc["input_ids"].shape[1]:]
        out += tok.batch_decode(new, skip_special_tokens=True)
    return [text.strip() for text in out]


def test_chats(split="test"):
    """Prompts (system + user) and reference replies of a split."""
    chats = chat_dataset()[split]["messages"]
    return ([m[:-1] for m in chats],
            [m[-1]["content"] for m in chats])


def style_report(texts, refs) -> dict:
    """House style and content measures of replies, as shares."""
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    styles = [data.check_style(t) for t in texts]
    tags = [(data.source_tag(t), data.source_tag(r))
            for t, r in zip(texts, refs)]
    overlap = [rouge.score(r, t)["rougeL"].fmeasure
               for t, r in zip(texts, refs)]
    n = len(texts)
    return {
        "house style": sum(s["ok"] for s in styles) / n,
        "tag on last line": sum(s["source_tag"]
                                for s in styles) / n,
        "right tag": sum(got == want for got, want in tags) / n,
        "ROUGE-L": sum(overlap) / n,
        "words": sum(len(t.split()) for t in texts) / n,
        "refusals": sum(t == data.REFUSAL for t in texts) / n,
    }
