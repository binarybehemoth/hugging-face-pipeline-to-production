from huggingface_hub import (get_inference_endpoint,
                             list_inference_endpoints)

endpoint = get_inference_endpoint("ticket-router",
                                  namespace="your-name")
print(endpoint.status)                 # for example "paused"
endpoint.resume(running_ok=True).wait(timeout=900)
endpoint.update(min_replica=1, max_replica=2)   # "updating"
endpoint.wait(timeout=900)
endpoint.update(min_replica=0, scale_to_zero_timeout=30)
endpoint.scale_to_zero()               # wakes on the next request
print(endpoint.fetch().status)         # "scaledToZero"
for e in list_inference_endpoints(namespace="*"):
    print(e.name, e.status, e.repository, e.type)
endpoint.delete()                      # cannot be undone
