from transformers import pipeline
from transformers.decision import DecisionConfig

import lantern.data
from lantern import show

dec = pipeline("decision", model="Qwen/Qwen3-0.6B")
ticket = ("My tent arrived with a torn fly and I leave for a "
          "trip on Friday. Order LL-48213. Please send a "
          "replacement today!")
questions = {
    "today": {"type": "noul", "instructions":
              "Does the customer need an answer today?"},
    "topic": {"type": "choice", "instructions":
              "What is the message about?", "criteria": {
                  "shipping": "where a parcel is",
                  "defect": "a product that is broken or faulty",
                  "refund": "money that should come back"}},
    "mood": {"type": "score", "instructions":
             "How upset is the customer?",
             "criteria": ["calm", "annoyed", "angry"]}}
request = {"state": ticket, "questions": questions}
for name, a in dec(request).items():
    p = a.get("probabilities", {})
    print(name, a["type"], a[a["type"]],
          [round(x, 3) for x in p.values()])
inputs, qs = dec.decision_config.prepare_inputs(request,
                                                dec.tokenizer)[1]
text = dec.tokenizer.decode(inputs["input_ids"][0])
show.say(text[text.index("What is"):])

try:
    dec(ticket, questions=questions)
except TypeError as e:
    print("TypeError:", show.cut(str(e), 54))
hot = pipeline("decision", model=dec.model,
               tokenizer=dec.tokenizer, decision_config=
               DecisionConfig(temperature={"choice": 2}))
probs = hot(request)["topic"]["probabilities"]
print("temperature 2:", [round(x, 3) for x in probs.values()])

tickets = lantern.data.tickets("test")[:30]
urgent = {"urgent": {"type": "noul", "instructions":
                     "Is this customer message urgent?"}}
p = [dec({"state": t["text"], "questions": urgent})["urgent"]
     ["noul"] for t in tickets]
gold = [t["priority"] == "urgent" for t in tickets]
for threshold in (0.5, 0.9):
    flag = [x >= threshold for x in p]
    acc = sum(f == g for f, g in zip(flag, gold)) / len(gold)
    print(f"urgent at {threshold}: flagged {sum(flag)}/30 "
          f"({sum(gold)} are urgent), accuracy {acc:.2f}")
print(f"mean probability {sum(p) / len(p):.3f}")
