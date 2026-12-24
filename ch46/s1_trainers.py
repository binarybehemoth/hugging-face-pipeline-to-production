import trl

from lantern import show

names = sorted(n for n in dir(trl) if n.endswith("Trainer"))
parents = {" -> ".join(base.__name__
                       for base in getattr(trl, n).__mro__[1:3])
           for n in names}
print(f"TRL {trl.__version__}: {len(names)} trainers,",
      "parents", parents)
show.say(", ".join(names))
