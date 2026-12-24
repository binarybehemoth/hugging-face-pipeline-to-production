import time

from gradio_client import Client

t = time.perf_counter()
client = Client("gradio/mcp_tools", verbose=False)
print(f"{client.src} ({time.perf_counter() - t:.0f} s)")
t = time.perf_counter()
print(client.predict("2026", api_name="/prime_factors"),
      f"({time.perf_counter() - t:.1f} s)")
t = time.perf_counter()
job = client.submit("1001", api_name="/prime_factors")
print(job.result(), job.status().code,
      f"({time.perf_counter() - t:.1f} s)")
try:
    client.predict("7", api_name="/factors")
except ValueError as e:
    print(type(e).__name__, str(e).splitlines()[0])
