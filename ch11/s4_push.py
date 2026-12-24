from huggingface_hub import ModelCard, metadata_update

import lantern

path = lantern.work("ch11/ticket-router/README.md")
ModelCard.load(path).push_to_hub("your-name/ticket-router",
                                 create_pr=True)
metadata_update("your-name/ticket-router",
                {"datasets": ["your-name/larch-tickets"]})
