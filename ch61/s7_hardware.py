from huggingface_hub import HfApi

api = HfApi(token=False)
hw = {h.name: h for h in api.list_spaces_hardware()}
for name in ["cpu-basic", "zero-a10g", "cpu-upgrade", "t4-small",
             "l4x1", "a10g-small", "a100-large", "rtx-pro-6000"]:
    per_hour = round(float(hw[name].unit_cost_usd) * 60, 2)
    print(f"{name:12}  USD {per_hour:4.2f} an hour,"
          f" {per_hour * 720:7.2f} in 30 days")
rt = api.space_info("gradio/mcp_tools").runtime
print("gradio/mcp_tools:", rt.stage, rt.hardware, rt.sleep_time)
