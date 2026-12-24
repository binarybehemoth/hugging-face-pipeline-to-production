"""Answer to exercise 1 of Chapter 67: the calculator of s2_cost.py
with other inputs, and the utilization at which the nvidia-t4
endpoint costs as much per reply as the cheapest provider row."""
IN, OUT = 106, 30                   # tokens of a mean request, reply
CARD_W, REST_W = 65.8, 60.0


def hourly(usd_per_hour, tok_s, busy=1.0):  # USD per million replies
    return usd_per_hour / (tok_s / OUT * 3600 * busy) * 1e6


provider = IN * 0.03 + OUT * 0.15           # near-ai, gpt-oss-120b
for tok_s, usd_kwh in ((311, 0.20), (133, 0.30)):
    own = hourly((CARD_W + REST_W) / 1000 * usd_kwh, tok_s)
    endpoint = hourly(0.50, tok_s)
    need = endpoint / provider              # busy share for a tie
    print(f"{tok_s} tok/s, USD {usd_kwh}/kWh: own {own:.2f},"
          f" endpoint {endpoint:.2f} at 100% busy;"
          f" a tie needs {need:.0%} busy")
need_rate = hourly(0.50, 1) / provider      # tok/s for a tie at 100%
print(f"tie at full load needs {need_rate:.0f} tok/s on the T4")
