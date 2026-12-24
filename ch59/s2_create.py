from huggingface_hub import HfApi

CONFIG = dict(
    repository="your-name/ticket-router", framework="pytorch",
    task="text-classification", accelerator="cpu",
    instance_type="intel-spr", instance_size="x2", region="us",
    min_replica=0, max_replica=1, scale_to_zero_timeout=15,
    type="authenticated", namespace="your-name")

if __name__ == "__main__":   # importing CONFIG creates nothing
    api = HfApi()                # the token of `hf auth login`
    endpoint = api.create_inference_endpoint("ticket-router",
                                             **CONFIG)
    endpoint.wait(timeout=900, refresh_every=10)
    print(endpoint.client.text_classification(
        "Where is my order LL-48213?"))
    endpoint.pause()             # stops the billing
