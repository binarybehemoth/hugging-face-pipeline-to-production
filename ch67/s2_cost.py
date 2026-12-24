TOK_S = 311         # tokens out per second, 8 clients (s2_power)
CARD_W = 65.8       # the card while serving (s2_power)
REST_W = 60.0       # rest of the machine: ASSUMED, no wall meter
USD_KWH = 0.20      # electricity price: ASSUMED
IN, OUT = 106, 30   # mean tokens in and out per reply (s2_power)

def hourly(usd_per_hour, busy=1.0):    # USD per million replies
    return usd_per_hour / (TOK_S / OUT * 3600 * busy) * 1e6

def per_token(usd_in, usd_out):        # prices per million tokens
    return IN * usd_in + OUT * usd_out

power = (CARD_W + REST_W) / 1000 * USD_KWH     # USD per hour
places = {
    "own machine, whole": hourly(power),
    "Job t4-small, busy": hourly(0.40),        # 62.9
    "Endpoint nvidia-t4, busy": hourly(0.50),  # 59.7
    "Endpoint nvidia-t4, 10% busy": hourly(0.50, busy=0.1),
    "gpt-oss-120b, near-ai": per_token(0.03, 0.15),    # 58.1
    "gpt-oss-120b, sambanova": per_token(0.14, 0.95),
}
print(f"electricity: USD {power:.4f} an hour,"
      f" {power / TOK_S / 3600 * 1e6:.3f} per million tokens out")
print(f"{'place':30}{'USD per million replies':>26}")
for place, usd in places.items():
    print(f"{place:30}{usd:26.2f}")
