from transformers import pipeline

from lantern import data, show

router = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/ModernBERT-base-zeroshot-v2.0")
print(router.device, router.model.dtype)
ticket = data.tickets("test")[7]
show.say(ticket["text"])
out = router(ticket["text"], candidate_labels=list(data.LABELS))
for label, score in zip(out["labels"][:3], out["scores"][:3]):
    print(f"  {label:17} {score:.3f}")
print("keys:", list(out), "| gold:", ticket["label"])
