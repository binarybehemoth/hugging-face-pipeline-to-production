"""Exercise 1: more README keys, one of them wrong."""
from huggingface_hub import SpaceCard, SpaceCardData

for hw in ["h100", "cpu-basic"]:
    data = SpaceCardData(title="Ticket Router Demo", sdk="static",
                         app_file="index.html",
                         datasets=["your-name/larch-tickets"],
                         suggested_hardware=hw)
    card = SpaceCard.from_template(
        data, template_str="---\n{{ card_data }}\n---\n")
    try:
        card.validate(repo_type="space")
        print(hw, "-> valid")
    except ValueError as e:
        print(hw, "->", str(e)[:160])
