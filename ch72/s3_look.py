import statistics
import time
from collections import Counter

from PIL import Image

from desk import Desk
from lantern import data, show

desk = Desk()
photos = data.photos()                 # 24 generated photos
right, wrong, secs = 0, Counter(), []
for p in photos:
    image = Image.open(p["path"]).convert("RGB")
    t = time.perf_counter()
    category, prob, text = desk.look(image)
    secs.append(time.perf_counter() - t)
    right += category == p["category"]
    if category != p["category"]:
        wrong[category] += 1
    if p["id"] in ("P-01", "P-02", "P-03"):
        show.say(f"{p['id']} ({p['category']}) -> {category}"
                 f" {prob:.2f} | {show.safe(text)}")
print(f"category right: {right} of {len(photos)}")
print("wrong answers went to:", dict(wrong.most_common()))
print(f"first photo {secs[0]:.1f} s (loading), then median"
      f" {statistics.median(secs[1:]):.2f} s a photo")
