"""Chapter 45: a QLoRA adapter for SmolLM2-1.7B-Instruct in 4 bits."""
import json
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          PrinterCallback, Trainer, TrainingArguments,
                          set_seed)

import lantern
from ch36.build import chat_dataset
from ch44.lora import encode_chat, lora_config
from lantern import hw

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def bnb_config(compute_dtype=torch.bfloat16) -> BitsAndBytesConfig:
    """NF4 weights, double quantization, 16-bit compute."""
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype)


def load_4bit(model_id=MODEL_ID):
    """The model in NF4 on the GPU, and its tokenizer."""
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = "<|endoftext|>"     # padding is not the end
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", quantization_config=bnb_config())
    return model, tok


def train_qlora(out_dir=None, steps=150, batch_size=4,
                learning_rate=2e-4, seed=0) -> Path:
    """Train a QLoRA adapter on the shop's chats and save it."""
    out_dir = Path(out_dir or lantern.work("ch45/qlora-1.7b"))
    set_seed(seed)                      # before A is drawn
    model, tok = load_4bit()            # NF4 base, bf16 compute
    train = chat_dataset()["train"].map(
        encode_chat, fn_kwargs={"tok": tok},
        remove_columns=["messages"])
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config(r=16))
    args = TrainingArguments(
        output_dir=str(out_dir), max_steps=steps,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate, lr_scheduler_type="cosine",
        warmup_steps=0.05, logging_steps=25, save_strategy="no",
        report_to="none", disable_tqdm=True, seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=DataCollatorForSeq2Seq(tok))
    trainer.remove_callback(PrinterCallback)
    with hw.peak() as p:
        trainer.train()
    model.save_pretrained(out_dir)      # the adapter only
    trainer.save_state()                # trainer_state.json
    run = {"seconds": p.seconds, "peak_gpu_mb": p.gpu_mb}
    (out_dir / "run.json").write_text(json.dumps(run))
    return out_dir


def ensure_qlora() -> Path:
    """The adapter's folder; trains it if it is missing."""
    out_dir = lantern.work("ch45/qlora-1.7b")
    if not (out_dir / "adapter_config.json").exists():
        print("building ch45/qlora-1.7b: about 14 minutes on a"
              " 4 GB GPU")
        train_qlora(out_dir)
    return out_dir


def merge_to_16bit(out_dir=None) -> Path:
    """Merge the adapter into the bfloat16 model on the CPU, save."""
    out_dir = Path(out_dir or lantern.work("ch45/merged-1.7b"))
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(
        base, ensure_qlora()).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained(out_dir)
    return out_dir
