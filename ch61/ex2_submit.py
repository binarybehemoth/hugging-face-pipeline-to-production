"""Exercise 2: five jobs at once against five calls in a row."""
import time

from gradio_client import Client

client = Client("gradio/mcp_tools", verbose=False)
numbers = ["84", "360", "1001", "2026", "65536"]
client.predict("2", api_name="/prime_factors")      # warm up
t = time.perf_counter()
jobs = [client.submit(n, api_name="/prime_factors") for n in numbers]
results = [job.result() for job in jobs]             # in order
print(f"submit x5: {time.perf_counter() - t:.1f} s", results)
t = time.perf_counter()
results = [client.predict(n, api_name="/prime_factors")
           for n in numbers]
print(f"predict x5: {time.perf_counter() - t:.1f} s", results)
