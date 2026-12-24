from ch38.router import train_router

trainer = train_router(hub_model_id="your-name/ticket-router",
                       hub_private_repo=True)
commit = trainer.push_to_hub(commit_message="Router, 3 epochs")
print(commit.oid[:8])
