from huggingface_hub import HfApi

api = HfApi()                     # an organization admin's token
org = "your-org"
support = api.create_resource_group(
    org, "support-models",
    users={"lead-engineer": "admin", "ml-engineer": "write",
           "support-lead": "read"})
assistant = api.create_resource_group(
    org, "assistant",
    users={"lead-engineer": "admin", "ml-engineer": "write",
           "contractor": "contributor"})
for group, repos in ((support, ["ticket-router", "ticket-entities"]),
                     (assistant, ["lantern-assistant"])):
    for name in repos:
        api.create_repo(f"{org}/{name}", private=True,
                        resource_group_id=group.id, region="eu")
api.create_repo(f"{org}/larch-tickets", repo_type="dataset",
                private=True, resource_group_id=support.id)
api.update_resource_group(org, support.id,      # Enterprise only
                          spend_limits={"total": 10000})
api.update_resource_group(org, assistant.id,    # Enterprise only
                          spend_limits={"total": 30000, "jobs": 20000})
