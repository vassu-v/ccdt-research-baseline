"""Build notebooks/E2_full.ipynb from scripts/{e1_lib,e1_run,s1_run,e2_scale_opd,e2_run,e2_full}.py.

Re-run after editing any of them:  python3 scripts/build_e2_full_notebook.py
"""
import json
import os

from build_e1_notebook import ROOT, code, md, read

SCRIPTS = ("e1_lib.py", "e1_run.py", "s1_run.py", "e2_scale_opd.py", "e2_run.py", "e2_full.py")
cells = [md(r"""
# E2 (arm FULL): all latents (STE) + group scales + RMSNorm gains of a 2-bit Qwen3-1.7B (topic B)

The comparator of arm ON: same start, loss, prompts, round structure and token budget.
Needs the finished ON run attached (`kernel_sources` in `kaggle/topic-b-e2-full*.json`), and S1's
output for rho and the refit baseline. Latent learning-rate sweep on ON's teacher traces, on-policy
training, MATH evaluation, gates.

Plan and gates: `topic/reviews/method_redteam_and_e2_plan.md`, section 2.
Outputs: `e2_full_results/` (`decision.json`, `history.json`, `full.pt`; `full_resume.pt`, about
11 GB, only while the run is unfinished).
"""),
    code(r"""
import os, subprocess, sys, time
os.environ["E2_T0"] = str(time.time())      # the time budget counts from here
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets>=3.0",
                "accelerate", "math-verify", "safetensors"], check=True)
"""),
    *[code(f"%%writefile {n}\n" + read(n)) for n in SCRIPTS],
    code(r"""
r = subprocess.Popen([sys.executable, "-u", "e2_full.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in r.stdout:
    print(line, end="")
# no assert: a failed kernel could lose the checkpoint and the arms that did finish
print("exit code", r.wait())
"""),
    code(r"""
for f in ("e2_full_results/sweep_latent.json", "e2_full_results/e2_full_manifest.json",
          "e2_full_results/decision.json"):
    if os.path.exists(f):
        print(f, open(f).read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "E2_full.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
