from huggingface_hub import HfApi, InferenceClient

api = HfApi()                     # an organization admin's token
org = "your-org"
group = api.create_resource_group(
    org, "support-models",
    users={"your-name": "admin", "a-colleague": "contributor"},
    auto_join_role="read", auto_join_scope="read_plus")
api.update_resource_group(        # Enterprise; amounts in cents
    org, group.id, spend_limits={"total": 20000, "jobs": 5000})
api.create_repo(f"{org}/ticket-router", private=True,
                resource_group_id=group.id, region="eu")
client = InferenceClient(bill_to=org)   # header X-HF-Bill-To
