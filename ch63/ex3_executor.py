from smolagents.local_python_executor import LocalPythonExecutor

for allowed, code in ((["random"], "import random\nrandom._os"),
                      (["*"], "import os\nlen(os.listdir('.')) > 0")):
    ex = LocalPythonExecutor(additional_authorized_imports=allowed)
    ex.send_tools({})
    try:
        print(allowed, "ran:", ex(code).output)
    except Exception as e:
        print(allowed, str(e).split("due to: ")[-1])
