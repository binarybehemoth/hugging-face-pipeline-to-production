import os
import pkgutil

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"   # no warning
import trl
import trl.experimental

from lantern import show

stable = sorted(n for n in dir(trl) if n.endswith("Trainer"))
print(f"TRL {trl.__version__}, stable ({len(stable)}):")
show.say(", ".join(stable), indent="  ")
modules = [m.name for m in pkgutil.iter_modules(
    trl.experimental.__path__) if m.name != "utils"]
print(f"trl.experimental ({len(modules)} modules):")
show.say(", ".join(modules), indent="  ")
gone = [n for n in ("PPOTrainer", "DDPOTrainer",
                    "IterativeSFTTrainer") if not hasattr(trl, n)]
print("removed:", ", ".join(gone))
