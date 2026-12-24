"""Chapter 46: Lantern, the shop assistant, fine-tuned with TRL.

ensure_assistant() -> Path of the merged model (trains if missing)
generate_reply(model, tok, question) -> str
"""
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoTokenizer, PrinterCallback
from trl import SFTConfig, SFTTrainer

import lantern
from ch36.build import chat_dataset
from lantern import data

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"


def sft_config(out_dir, epochs=2, seed=0) -> SFTConfig:
    """The settings of the assistant's run."""
    return SFTConfig(
        output_dir=str(out_dir), num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,   # 8 chats a step
        per_device_eval_batch_size=4,    # 16 ran out of memory
        learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_steps=0.05, max_length=512,
        assistant_only_loss=True,        # the replies only
        bf16=False,                      # float32 on this card
        eval_strategy="epoch", logging_steps=25,
        save_strategy="no", report_to="none",
        disable_tqdm=True, seed=seed)


def train_assistant(epochs=2, seed=0, out_dir=None) -> Path:
    """Train the adapter, save it, and save a merged copy."""
    out_dir = Path(out_dir or lantern.work("ch46"))
    adapter = out_dir / "assistant-adapter"
    chats = chat_dataset()               # 1,000 / 100 / 100
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = "<|endoftext|>"      # padding is not the end
    trainer = SFTTrainer(
        model=MODEL_ID,                  # loads in float32
        args=sft_config(adapter, epochs, seed),
        train_dataset=chats["train"],
        eval_dataset=chats["validation"],
        processing_class=tok,
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    trainer.save_model(str(adapter))     # adapter and tokenizer
    trainer.save_state()                 # trainer_state.json
    merged = trainer.model.merge_and_unload()
    merged.config.use_cache = True       # Trainer stored False
    merged = merged.to(torch.bfloat16)   # 724 MB, not 1.45 GB
    merged.save_pretrained(out_dir / "assistant-merged")
    tok.save_pretrained(out_dir / "assistant-merged")
    return out_dir / "assistant-merged"


def ensure_assistant() -> Path:
    """The merged assistant's folder; trains it when missing."""
    folder = lantern.work("ch46/assistant-merged")
    if not (folder / "model.safetensors").exists():
        print("building ch46/assistant: about 13 minutes on a"
              " 4 GB GPU")
        train_assistant()
    return folder


@torch.no_grad()
def generate_reply(model, tok, question,
                   max_new_tokens=96) -> str:
    """A greedy reply; a string gets the shop's system prompt."""
    if isinstance(question, str):
        question = [
            {"role": "system", "content": data.SYSTEM_PROMPT},
            {"role": "user", "content": question}]
    enc = tok.apply_chat_template(
        question, add_generation_prompt=True,
        return_tensors="pt").to(model.device)
    ids = model.generate(**enc, do_sample=False,
                         max_new_tokens=max_new_tokens)
    new = ids[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()
