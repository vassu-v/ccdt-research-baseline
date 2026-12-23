"""Build notebooks/E2_scale_opd.ipynb from scripts/{e1_lib,e1_run,s1_run,e2_scale_opd,e2_run}.py.

Re-run after editing any of them:  python3 scripts/build_e2_notebook.py
"""
import json
import os

from build_e1_notebook import ROOT, code, md, read

SCRIPTS = ("e1_lib.py", "e1_run.py", "s1_run.py", "e2_scale_opd.py", "e2_run.py")
cells = [md(r"""
# E2 (arm ON): distil group scales and RMSNorm gains of a 2-bit Qwen3-1.7B (topic B)

Start: public calibrated W2 g128 checkpoint (`BoyuannnZ/w2_1.7`); teacher `Qwen/Qwen3-1.7B`.
Theta learning-rate sweep on teacher traces, then on-policy Dynamic KL, then MATH evaluation on S1's
problems (ON, ON with per-linear mean theta, half-budget checkpoint). The FULL arm is not included.

Resume: attach the earlier session's output (`kernel_sources` in `kaggle/topic-b-e2*.json`).
Plan and gates: `topic/reviews/method_redteam_and_e2_plan.md`, section 2.
Outputs: `e2_results/` (`sweep.json`, `history.json`, `decision.json`, `on.pt`).
"""),
    code(r"""
import os, subprocess, sys, time
os.environ["E2_T0"] = str(time.time())      # the time budget counts from here
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets>=3.0",
                "accelerate", "math-verify", "safetensors"], check=True)
"""),
    *[code(f"%%writefile {n}\n" + read(n)) for n in SCRIPTS],
    code(r"""
r = subprocess.Popen([sys.executable, "-u", "e2_run.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in r.stdout:
    print(line, end="")
# no assert: a failed kernel could lose the checkpoint and the arms that did finish
print("exit code", r.wait())
"""),
    code(r"""
for f in ("e2_results/sweep.json", "e2_results/e2_manifest.json", "e2_results/decision.json"):
    if os.path.exists(f):
        print(f, open(f).read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "E2_scale_opd.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
