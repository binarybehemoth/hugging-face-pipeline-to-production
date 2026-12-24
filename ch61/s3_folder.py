from huggingface_hub import SpaceCard, SpaceCardData

import lantern

folder = lantern.work("ch61/ticket-router-demo")
data = SpaceCardData(
    title="Ticket Router Demo", sdk="static",
    app_file="index.html", license="apache-2.0",
    models=["your-name/ticket-router"],
    colorFrom="gray", colorTo="blue")
card = SpaceCard.from_template(
    data, template_str="---\n{{ card_data }}\n---\n")
card.save(folder / "README.md")
(folder / "index.html").write_text(
    "<p>The router page of Chapter 73 goes here.</p>\n")

print((folder / "README.md").read_text(encoding="utf-8").strip())
back = SpaceCard.load(folder / "README.md")
back.validate(repo_type="space")              # asks the Hub
print("valid:", back.data.sdk, back.data.app_file,
      sorted(p.name for p in folder.iterdir()))
