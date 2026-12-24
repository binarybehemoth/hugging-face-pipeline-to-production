from assistant_app import look_up, respond
from ch63.desk import score
from lantern import show

facts = look_up("Can I still return order LL-48203?")
print({k: facts[k] for k in ("intent", "p")}, "tools:",
      *[k for k in facts if k not in ("intent", "p")])
r = score(lambda question: respond(question, history=[]),
          show=False)
print(f"{r['right']}/{r['total']} right in {r['seconds']:.1f} s"
      " (CPU, no server running); wrong:",
      *[row["task"] for row in r["rows"] if not row["ok"]])
for row in r["rows"]:
    if row["task"] in (4, 9):
        show.say(f"{row['task']}: {row['answer']}")
