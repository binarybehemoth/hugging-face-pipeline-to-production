import time

from smolagents.local_python_executor import LocalPythonExecutor
import lantern

tests = {"import os": "import os",
         "open()": "open('secret.txt').read()",
         "dunder": "().__class__.__bases__[0].__subclasses__()",
         "50 MB string": "len('a' * 50_000_000)",
         "busy loop": "n = 0\nwhile True:\n    n += 1",
         "sleep 40 s": "import time\ntime.sleep(40)"}
ex = LocalPythonExecutor(additional_authorized_imports=[])
ex.send_tools({})                    # safe built-ins, no tools
for name, code in tests.items():
    t = time.perf_counter()
    try:
        res = f"ran: {ex(code).output!r}"
    except Exception as e:
        res = f"{type(e).__name__}: {e}".split("due to: ")[-1]
    res = res.replace("InterpreterError: ", "").splitlines()[0]
    print(f"{name:12} {time.perf_counter() - t:4.1f} s", res[:45])

target = lantern.work("ch63/agent-wrote-this.txt")
ex2 = LocalPythonExecutor(["pathlib"])   # one module allowed
ex2.send_tools({})
ex2(f"import pathlib\npathlib.Path({str(target)!r})"
    ".write_text('the agent was here')")
print("pathlib authorized, file written:", target.exists())
target.unlink()
