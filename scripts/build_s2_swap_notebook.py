"""Build notebooks/S2_swap_factorial.ipynb from scripts/{e1_lib,e1_run,s1_run,fastgen,s2_swap}.py.

Re-run after editing any of them:  python3 scripts/build_s2_swap_notebook.py
"""
import json
import os

from build_e1_notebook import ROOT, code, md, read

cells = [md(r"""
# S2-swap: where does 2-bit recovery sit? Codes x scales x gains, no training (topic B)

Needs S1's outputs (restored by the Kaggle bundle from `results/qr-topic-b-s1/`); it stops at once
without `A_start.json`, and runs nothing if S1's OnQ - start gap cannot reach 15 points.

One session: first S1's unfinished arms (only the problems missing from their jsonl files, under S1's
fingerprint), then the eight S2 arms. Generation uses a preallocated KV cache (`fastgen.py`); the refit
solve runs on the CPU. Rules: `topic/EXPERIMENTS.md`, "S2-swap". Time depends on the decode speed on the
T4, which is not measured. Outputs: `e1_results/decision_s2.json`.
"""),
    code(r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets>=3.0",
                "accelerate", "math-verify", "safetensors"], check=True)
"""),
    code("%%writefile e1_lib.py\n" + read("e1_lib.py")),
    code("%%writefile e1_run.py\n" + read("e1_run.py")),
    code("%%writefile s1_run.py\n" + read("s1_run.py")),
    code("%%writefile fastgen.py\n" + read("fastgen.py")),
    code("%%writefile s2_swap.py\n" + read("s2_swap.py")),
    code(r"""
r = subprocess.Popen([sys.executable, "-u", "s2_swap.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in r.stdout:
    print(line, end="")
# no assert: a failed kernel could lose the arms that did finish
print("exit code", r.wait())
"""),
    code(r"""
import os
if os.path.exists("e1_results/data/pack.pt"):
    os.remove("e1_results/data/pack.pt")        # several GB, rebuilt when needed
if os.path.exists("e1_results/decision_s2.json"):
    print(open("e1_results/decision_s2.json").read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "S2_swap_factorial.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
