import re

import torch
from transformers import pipeline

import lantern
from ch13.baseline import zero_shot_router
from lantern import shop, show

note = lantern.work("ch23/order-note-words.wav")   # made in 23.3
asr = pipeline("automatic-speech-recognition",
               model="moonshine-ai/moonshine-tiny",
               device="cpu", dtype=torch.float32)
heard = asr(str(note))["text"].strip()             # 24 kHz file
intent = zero_shot_router([heard])[0]
m = re.search(r"\bL\.?\s*L\W*(\d{5})\b", heard, re.IGNORECASE)
order_id = f"LL-{m.group(1)}" if m else None
p = shop.track_parcel(order_id) if order_id else {}
show.kv({"heard": heard, "intent": intent, "order": order_id,
         "status": p.get("status"), "stuck": p.get("stuck"),
         "quiet days": p.get("business_days_since_last_scan")})
