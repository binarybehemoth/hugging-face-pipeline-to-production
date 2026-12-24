import diffusers

names = dir(diffusers)
tests = {
    "pipelines": lambda n: n.endswith("Pipeline"),
    "  modular": lambda n: n.endswith("ModularPipeline"),
    "  video": lambda n: n.endswith("Pipeline") and "Video" in n,
    "schedulers": lambda n: n.endswith("Scheduler"),
    "ControlNets": lambda n: n.endswith("ControlNetModel")}
print("diffusers", diffusers.__version__)
for label, test in tests.items():
    print(f"{label:12}", sum(map(test, names)))
try:
    from diffusers import AutoPipelineForText2Image  # noqa: F401
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[-1][:50])
