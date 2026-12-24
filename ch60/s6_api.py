import httpx
from gradio_client import Client

from s2_router_app import demo        # the app of 60.2

_, url, _ = demo.launch(server_name="127.0.0.1",
                        server_port=21608,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    job = client.submit("cancel LL-48226", api_name="/route")
    print("job:", job.result()["label"], job.status().code)

    # the same call without the client: two plain HTTP requests
    r = httpx.post(url + "gradio_api/call/route",
                   json={"data": ["My boots leak at the seam."]})
    event_id = r.json()["event_id"]
    with httpx.stream("GET", url + "gradio_api/call/route/"
                      + event_id) as events:
        for line in events.iter_lines():
            if line:
                print(line[:64])
finally:
    demo.close(verbose=False)
