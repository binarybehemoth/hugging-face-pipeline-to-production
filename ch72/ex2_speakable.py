"""Exercise 2: what a voice makes of ids, amounts and dates (CPU)."""
import re

import lantern
from desk import Desk, speakable
from lantern import show

MONTHS = ("January February March April May June July August"
          " September October November December").split()


def speakable_dates(reply):
    """speakable() plus ISO dates read as words."""
    def words(m):
        year, month, day = m.groups()
        return f"{MONTHS[int(month) - 1]} {int(day)}, {year}"
    return speakable(re.sub(r"\b(\d{4})-(\d\d)-(\d\d)\b", words,
                            reply))


desk = Desk()
text = "Order LL-48213 shipped on 2026-11-30 for USD 129.00."
for name, said in (("as written", text),
                   ("speakable", speakable(text)),
                   ("with dates", speakable_dates(text))):
    wav = lantern.work(f"ch72/ex2-{name.replace(' ', '-')}.wav")
    seconds = desk.speak(said, wav)
    show.say(f"{name} ({seconds:.1f} s): {said}")
    show.say("   heard: " + show.safe(desk.hear(wav)))
