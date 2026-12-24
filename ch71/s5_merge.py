import lantern
from ch45.qlora import merge_to_16bit
from lantern import hw, show

out = lantern.work("ch71/merged-1.7b")
with hw.peak() as p:              # CPU: load bf16, merge, save
    folder = merge_to_16bit(out)
print(p)
show.say(", ".join(f"{f.name} {show.size(f.stat().st_size)}"
                   for f in sorted(folder.iterdir())))
