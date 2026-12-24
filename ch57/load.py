"""Chapter 57: a small asynchronous load tester for HTTP services.

load_test(url, payloads, concurrency=8, *, warmup=1, timeout=300)
    -> dict: n, concurrency, req_per_s, p50_ms, p95_ms, p99_ms,
             mean_ms, wall_s, errors, replies (JSON, in order)
"""
import asyncio
import statistics
import time

import httpx


async def _run(url, payloads, concurrency, warmup, timeout):
    gate = asyncio.Semaphore(concurrency)   # at most N in flight
    lat, replies = [], [None] * len(payloads)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for body in payloads[:warmup]:      # not measured
            await client.post(url, json=body)

        async def one(i, body):
            async with gate:
                start = time.perf_counter()
                try:
                    r = await client.post(url, json=body)
                    replies[i] = r.raise_for_status().json()
                except httpx.HTTPError:
                    return                  # counted as an error
                lat.append(time.perf_counter() - start)

        start = time.perf_counter()
        await asyncio.gather(*map(one, range(len(payloads)),
                                  payloads))
        return lat, replies, time.perf_counter() - start


def load_test(url, payloads, concurrency=8, *, warmup=1,
              timeout=300) -> dict:
    """POST every payload, at most `concurrency` at a time."""
    lat, replies, wall = asyncio.run(
        _run(url, payloads, concurrency, warmup, timeout))
    q = statistics.quantiles(lat, n=100, method="inclusive")
    return {"n": len(payloads), "concurrency": concurrency,
            "req_per_s": len(lat) / wall,
            "p50_ms": q[49] * 1000, "p95_ms": q[94] * 1000,
            "p99_ms": q[98] * 1000,
            "mean_ms": statistics.mean(lat) * 1000,
            "wall_s": wall, "errors": len(payloads) - len(lat),
            "replies": replies}
