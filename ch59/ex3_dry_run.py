"""Exercise 3: print the creation request, then a GPU variant."""
from huggingface_hub import HfApi

from ch10.wire import dry
from ch59.s2_create import CONFIG

api = HfApi()
dry(api.create_inference_endpoint, "ticket-router", **CONFIG)
gpu = dict(CONFIG, accelerator="gpu", instance_type="nvidia-t4",
           instance_size="x1", min_replica=1, max_replica=3,
           scale_to_zero_timeout=None,
           scaling_metric="pendingRequests", scaling_threshold=1.5)
dry(api.create_inference_endpoint, "ticket-router-gpu", **gpu)
