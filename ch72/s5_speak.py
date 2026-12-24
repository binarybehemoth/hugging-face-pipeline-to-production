import statistics
import time

import lantern
from desk import Desk, speakable
from lantern import data, show

desk = Desk()
notes = data.voice_notes()        # 12 notes, synthetic speech
refused, t_reply, t_speech, audio = 0, [], [], []
for n in notes:
    text = desk.hear(n["path"])
    t = time.perf_counter()
    reply = desk.answer(text)
    t_reply.append(time.perf_counter() - t)
    t = time.perf_counter()
    wav = lantern.work(f"ch72/reply-{n['id']}.wav")
    audio.append(desk.speak(speakable(reply), wav))
    t_speech.append(time.perf_counter() - t)
    refused += "can't answer that" in reply
    if n["id"] in ("V-05", "V-08"):
        show.say(f"{n['id']}: {show.cut(show.safe(text), 56)}")
        show.say(show.safe(reply), indent="   ")
rtf = sum(t_speech[1:]) / sum(audio[1:])
print(f"refusals: {refused} of {len(notes)}")
print(f"reply: median {statistics.median(t_reply[1:]):.1f} s;"
      f" speech: median {statistics.median(t_speech[1:]):.1f} s"
      f" for {statistics.median(audio):.1f} s of audio")
print(f"real-time factor {rtf:.2f} (notes 2-12, after loading)")
example = "A refund of USD 129.00 for LL-48213 is on its way."
show.say("speakable: " + speakable(example + "\n[hb-005]"))
raw = lantern.work("ch72/reply-with-tag.wav")
desk.speak(reply, raw)            # the last reply, tag included
show.say("tag spoken, heard back: " + show.safe(desk.hear(raw)))
