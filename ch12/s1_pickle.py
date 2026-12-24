import pickle
import pickletools

import lantern


class Surprise:
    def __reduce__(self):  # how to rebuild me: call print(...)
        return (print, ("printed by the file",))


path = lantern.work("ch12/pickle") / "weights.pkl"
path.write_bytes(pickle.dumps({"w": [0.5, 1.5], "x": Surprise()}))
print(path.name, path.stat().st_size, "bytes")
data = pickle.loads(path.read_bytes())
print("loaded:", data)
ops = list(pickletools.genops(path.read_bytes()))  # never runs
print("strings:", [a for op, a, pos in ops if type(a) is str])
print("calls:", [op.name for op, a, pos in ops
                 if op.name in ("STACK_GLOBAL", "REDUCE")])
