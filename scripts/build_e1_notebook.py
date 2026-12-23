"""Build notebooks/E1_rotated_scalar_init.ipynb from scripts/e1_lib.py and scripts/e1_run.py.

The notebook is self-contained: it writes both scripts to the working directory with
%%writefile, so it runs on Kaggle without cloning this repo.
Re-run this builder after editing either script:  python3 scripts/build_e1_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    return open(os.path.join(ROOT, "scripts", name)).read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md(r"""
# E1: Is a rotated scalar INT2 model a usable starting point for reasoning? (topic B)

**Question (H1).** Does randomized-Hadamard incoherence + GPTQ make a *scalar* INT2 g128 model
(2.14 bpw) usable for long chain-of-thought, before any training?

**Stages** (set by `e1_params.json`, default `smoke`): `smoke` (plumbing and speed), `core`
(A0 FP16, A2 GPTQ INT2, A3 Hadamard+GPTQ INT2), `extra` (RTN, Lloyd-Max, INT3, second rotation seed),
`e1b` (3-bit pinning).

**Pre-registered kill/go** (also in `topic/EXPERIMENTS.md`):
- Sanity: A0 MATH-100 >= 60% at the 8k budget, else fix prompt/parser first.
- GO: A3 MATH-100 >= 20% **and** A3 - A2 >= 10 points (paired bootstrap 95% CI > 0) **and** A3 termination >= 40%.
- KILL "PTQ init is enough": A3 < 10% or A3 - A2 < 5 points.

**Hardware.** Kaggle GPU T4 x2 (one arm per GPU), fp16. Model: DeepSeek-R1-Distill-Qwen-1.5B.
Run times are not yet measured; the smoke stage measures them. Outputs: `e1_results/`.
"""),
    code(r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets>=3.0",
                "accelerate", "math-verify"], check=True)
"""),
    code("%%writefile e1_lib.py\n" + read("e1_lib.py")),
    code("%%writefile e1_run.py\n" + read("e1_run.py")),
    code(r"""
# Stage and overrides. The Kaggle bundle writes e1_params.json itself; by hand, edit STAGE here.
import json, os
STAGE = "smoke"   # smoke | core | extra | e1b
if not os.path.exists("e1_params.json"):
    json.dump({"stage": STAGE}, open("e1_params.json", "w"))
print(open("e1_params.json").read())
"""),
    code(r"""
# Runs in subprocesses, so this kernel holds no GPU memory. Progress is printed per arm;
# full logs are in e1_results/logs/.
r = subprocess.Popen([sys.executable, "-u", "e1_run.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in r.stdout:
    print(line, end="")
# no assert: a failed kernel could lose the arms that did finish
print("exit code", r.wait(), "(non-zero: a run failed; see the log tail above)")
"""),
    code(r"""
for f in ("e1_results/decision.json", "e1_results/summary.csv"):
    if os.path.exists(f):
        print("=====", f); print(open(f).read())
"""),
]

if __name__ == "__main__":
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(ROOT, "notebooks", "E1_rotated_scalar_init.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(nb, open(out, "w"), indent=1)
    print("wrote", out)
