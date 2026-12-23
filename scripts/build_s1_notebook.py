"""Build notebooks/S1_public_checkpoints.ipynb from scripts/{e1_lib,e1_run,s1_run}.py.

Re-run after editing any of them:  python3 scripts/build_s1_notebook.py
"""
import json
import os

from build_e1_notebook import ROOT, code, md, read

cells = [md(r"""
# S0 + S1: what recovers a 2-bit Qwen3-1.7B? No training (topic B)

Public checkpoints: a calibrated W2 g128 start (`BoyuannnZ/w2_1.7`) and the OnQ release
(`BoyuannnZ/OnQ-Qwen3-1.7B-W2`); teacher `Qwen/Qwen3-1.7B`. Uploaders are not verified as paper authors.

**S0** recovers codes and scales from both and compares them. **S1** evaluates on a fixed MATH-500
subset (about 200 problems): teacher, start (also with a forced answer), OnQ, both code/scale swaps,
a rotated GPTQ start and a closed-form scale refit.

Gates: `topic/reviews/method_redteam_and_e2_plan.md`, section 2. Estimated about 3 T4-hours; not measured.
Outputs: `e1_results/` (`s0_report.json`, `decision.json`).
"""),
    code(r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets>=3.0",
                "accelerate", "math-verify", "safetensors"], check=True)
"""),
    code("%%writefile e1_lib.py\n" + read("e1_lib.py")),
    code("%%writefile e1_run.py\n" + read("e1_run.py")),
    code("%%writefile s1_run.py\n" + read("s1_run.py")),
    code(r"""
r = subprocess.Popen([sys.executable, "-u", "s1_run.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in r.stdout:
    print(line, end="")
# no assert: a failed kernel could lose the arms that did finish
print("exit code", r.wait())
"""),
    code(r"""
import os
if os.path.exists("e1_results/data/pack.pt"):
    os.remove("e1_results/data/pack.pt")        # several GB, rebuilt by S0 when needed
for f in ("e1_results/decision.json",):
    if os.path.exists(f):
        print(open(f).read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "S1_public_checkpoints.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
