"""Table 42.2: one training step of each recipe's model of Chapters
38-41 on a batch of its own shape (synthetic data), in float32, with
bfloat16 autocast and with float16 autocast plus a GradScaler.
Median milliseconds per step and peak MB, under cap_gpu_memory().
Run on a GPU (about three minutes on the book's machine)."""
import json
import math
import time

import torch
from transformers import (AutoModelForCausalLM, AutoModelForMaskedLM,
                          AutoModelForImageClassification,
                          AutoModelForQuestionAnswering,
                          AutoModelForSeq2SeqLM,
                          AutoModelForSequenceClassification,
                          WhisperForAudioClassification,
                          WhisperForConditionalGeneration)

import lantern
from lantern import hw, show

print(f"cap: {hw.cap_gpu_memory():,.0f} MB")
dev = "cuda"
D = "distilbert/distilbert-base-uncased"
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
      "bf16:", torch.cuda.is_bf16_supported(), "| natively:",
      torch.cuda.is_bf16_supported(including_emulation=False))
x = torch.randn(2048, 2048, device=dev)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    a = x.to(dt)
    a @ a
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    print(f"2048 x 2048 matmul, {dt}: "
          f"{(time.perf_counter() - t) / 20 * 1000:.1f} ms")
del x, a
hw.free()


def ids(*shape, hi=20000):
    return torch.randint(1000, hi, shape, device=dev)


def recipes():
    x = ids(32, 128)
    yield ("router, 32 x 128", lambda: AutoModelForSequenceClassification
           .from_pretrained(D, num_labels=8),
           {"input_ids": x, "labels": torch.randint(0, 8, (32,), device=dev)})
    x = ids(16, 384)
    yield ("QA reader, 16 x 384", lambda: AutoModelForQuestionAnswering
           .from_pretrained(D),
           {"input_ids": x,
            "start_positions": torch.randint(0, 384, (16,), device=dev),
            "end_positions": torch.randint(0, 384, (16,), device=dev)})
    x = ids(8, 256)
    yield ("MLM, 8 x 256", lambda: AutoModelForMaskedLM.from_pretrained(D),
           {"input_ids": x, "labels": torch.where(
               torch.rand(x.shape, device=dev) < 0.15, x, -100)})
    yield ("flan-t5-small, 8 x 384", lambda: AutoModelForSeq2SeqLM
           .from_pretrained("google/flan-t5-small"),
           {"input_ids": ids(8, 384, hi=30000),
            "labels": ids(8, 32, hi=30000)})
    x = ids(2, 256)
    yield ("SmolLM2-135M, 2 x 256", lambda: AutoModelForCausalLM
           .from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct",
                            dtype=torch.float32),
           {"input_ids": x, "labels": x})
    yield ("ViT-base, 16 photos", lambda: AutoModelForImageClassification
           .from_pretrained("google/vit-base-patch16-224", num_labels=3,
                            ignore_mismatched_sizes=True),
           {"pixel_values": torch.randn(16, 3, 224, 224, device=dev),
            "labels": torch.randint(0, 3, (16,), device=dev)})
    yield ("DeiT-tiny, 32 photos", lambda: AutoModelForImageClassification
           .from_pretrained("facebook/deit-tiny-patch16-224", num_labels=3,
                            ignore_mismatched_sizes=True),
           {"pixel_values": torch.randn(32, 3, 224, 224, device=dev),
            "labels": torch.randint(0, 3, (32,), device=dev)})
    yield ("whisper-tiny ASR, 8 clips", lambda: WhisperForConditionalGeneration
           .from_pretrained("openai/whisper-tiny"),
           {"input_features": torch.randn(8, 80, 3000, device=dev),
            "labels": ids(8, 24, hi=50000)})
    yield ("whisper-tiny classifier, 8", lambda: WhisperForAudioClassification
           .from_pretrained("openai/whisper-tiny", num_labels=14),
           {"input_features": torch.randn(8, 80, 3000, device=dev),
            "labels": torch.randint(0, 14, (8,), device=dev)})


def step_time(model, batch, prec, n=5):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=prec == "float16")
    dtype = torch.float16 if prec == "float16" else torch.bfloat16
    hw.free()
    times, finite = [], True
    try:
        for _ in range(n + 2):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype,
                                enabled=prec != "float32"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            finite = finite and math.isfinite(loss.item())
        ms = sorted(times[2:])[n // 2] * 1000
        peak = torch.cuda.max_memory_allocated() / 2**20
        return f"{ms:,.0f} ms, {peak:,.0f} MB" + ("" if finite else ", NaN")
    except torch.OutOfMemoryError:
        return "out of memory"
    finally:
        del opt, scaler
        hw.free()


rows = []
for name, make, batch in recipes():
    model = make().to(dev, dtype=torch.float32)
    row = {"recipe": name}
    for prec in ("float32", "bfloat16", "float16"):
        row[prec] = step_time(model, batch, prec)
    rows.append(row)
    print(row, flush=True)
    del model, batch
    hw.free()
lantern.work("ch42/precision.json").write_text(json.dumps(rows, indent=1))
show.table(rows, width=120)
