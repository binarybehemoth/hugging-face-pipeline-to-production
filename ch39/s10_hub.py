from transformers import PrinterCallback, Trainer

from ch39.common import args, new_model, parts

trainer = Trainer(model=new_model(), **parts, args=args(
    "hub", eval_strategy="epoch", save_strategy="epoch",
    push_to_hub=True, hub_model_id="your-name/ticket-router",
    hub_strategy="every_save", hub_private_repo=True))
trainer.remove_callback(PrinterCallback)
trainer.train()           # one commit per save, in the background
print(trainer.push_to_hub().oid[:8])    # "End of training"
