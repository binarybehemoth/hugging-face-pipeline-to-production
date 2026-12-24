import re
import shutil

from huggingface_hub import DatasetCard

import lantern
from lantern import data, show

out = lantern.work("ch74/release/larch-tickets")
shutil.copytree(lantern.work("ch35/larch-tickets"), out,
                dirs_exist_ok=True)
texts = [t["text"] for t in data.tickets()]
emails = sum("@example.com" in t for t in texts)
sign = r"(?i:thanks|cheers|regards|thank you),? [A-Z]\w+$"
names = sum(bool(re.search(sign, t, re.M)) for t in texts)
issues = (f"A fine-tuned router ranks 37 of the 40 among its 40 "
          f"least likely training labels. {emails} tickets hold an "
          f"invented address at example.com and {names} end with "
          f"an invented first name.\n\n## License")
card = DatasetCard.load(out / "README.md")
card.text = card.text.replace("## License", issues)
card.validate()                      # anonymous, as in 35.4
card.save(out / "README.md")
print(card.data.license, "|", card.data.pretty_name)
known = card.text.split("## Known issues")[1].split("## Lic")[0]
show.say(known.strip())
