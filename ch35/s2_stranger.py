from datasets import load_dataset

from lantern import show

try:
    load_dataset("your-name/larch-tickets")
except Exception as e:
    print(type(e).__name__)
    show.say(str(e).splitlines()[0])
