import time

import numpy as np
import onnxruntime as ort
import openvino as ov
from transformers import AutoTokenizer

import lantern
from ch54.export import ensure_onnx
from lantern import show

folder = ensure_onnx()
onnx_file = folder / "onnx" / "model.onnx"
core = ov.Core()
print(core.available_devices,
      core.get_property("CPU", "FULL_DEVICE_NAME"))
with lantern.hw.Timer() as t:
    model = ov.convert_model(onnx_file)
print(f"converted in {t.seconds:.1f} s")
out = lantern.work("ch54/openvino")
ov.save_model(model, out / "fp32.xml", compress_to_fp16=False)
ov.save_model(model, out / "fp16.xml")    # 16-bit weights
for f in sorted(out.glob("*.bin")):
    print(f"  {f.name:9} {show.size(f.stat().st_size):>7}")
compiled = {name: core.compile_model(out / f"{name}.xml", "CPU")
            for name in ("fp32", "fp16")}
print("computes in",
      compiled["fp16"].get_property("INFERENCE_PRECISION_HINT"))

options = ort.SessionOptions()
options.add_session_config_entry(
    "session.intra_op.allow_spinning", "0")
session = ort.InferenceSession(
    onnx_file, options, providers=["CPUExecutionProvider"])
runs = {f"OpenVINO {name}": (lambda enc, c=c: c(enc)["logits"])
        for name, c in compiled.items()}
runs["ONNX Runtime"] = lambda enc: session.run(None, enc)[0]
tok = AutoTokenizer.from_pretrained(folder)
one = dict(tok(["where is my order LL-48213? it was due friday"],
               return_token_type_ids=False, return_tensors="np"))
times = {name: [] for name in runs}
for n in range(6):             # blocks of 10; round 0 warms up
    for name, run in runs.items():
        for _ in range(10):
            t0 = time.perf_counter()
            run(one)
            if n > 0:
                times[name].append(time.perf_counter() - t0)
for name, values in times.items():
    ms = 1000 * np.median(values)
    print(f"{name:13} {ms:5.1f} ms a ticket")
