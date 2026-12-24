"""Exercise 4 (not run: paid service): score the test tickets on
the endpoint and pause it whatever happens."""
import time

from huggingface_hub import get_inference_endpoint

from lantern import data

tickets = data.tickets("test")
endpoint = get_inference_endpoint("ticket-router",
                                  namespace="your-name")
start = time.perf_counter()
try:
    endpoint.resume(running_ok=True).wait(timeout=900)
    ready = time.perf_counter()
    client = endpoint.client
    right = 0
    for t in tickets:
        label = client.text_classification(t["text"])[0].label
        right += label == t["label"]
    print(f"accuracy {right / len(tickets):.3f} on {len(tickets)}")
    print(f"start-up {ready - start:.0f} s,"
          f" scoring {time.perf_counter() - ready:.0f} s")
finally:
    endpoint.pause()          # stops the billing, even on errors
