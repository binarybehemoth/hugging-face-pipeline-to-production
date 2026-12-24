import time

import lantern
from common import run

pairs = {"seed in args only": dict(seed_first=False),
         "set_seed first": {},
         "full_determinism": dict(full_determinism=True)}
rows = []
for label, settings in pairs.items():
    runs = []
    for copy in "ab":
        start = time.perf_counter()
        losses, trainer = run(f"det-{copy}", **settings)
        acc = trainer.state.log_history[-2]["eval_accuracy"]
        runs.append((losses, acc, time.perf_counter() - start))
    (loss_a, acc_a, s_a), (loss_b, acc_b, s_b) = runs
    diff = max(abs(x - y) for x, y in zip(loss_a, loss_b))
    rows.append({"pair": label, "max loss diff": diff,
                 "accuracy a / b": f"{acc_a:.3f} / {acc_b:.3f}",
                 "seconds": f"{s_a:.0f} / {s_b:.0f}"})
lantern.show.table(rows, floats=4)
