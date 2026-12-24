import evaluate

acc = evaluate.load("accuracy")        # fetches a script, runs it
print(type(acc).__name__, "from",
      ".".join(type(acc).__module__.split(".")[:3]))
print(acc.compute(predictions=[0, 1, 1, 2],
                  references=[0, 1, 2, 2]))
