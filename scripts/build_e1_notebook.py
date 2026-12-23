"""Build notebooks/E1_rotated_scalar_init.ipynb from scripts/e1_lib.py and scripts/e1_gen_vllm.py.

The notebook is self-contained: it writes both scripts to the working directory with
%%writefile, so it runs on Kaggle/Colab without cloning this (private, unpushed) repo.
Re-run this builder after editing either script:  python3 scripts/build_e1_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = open(os.path.join(ROOT, "scripts", "e1_lib.py")).read()
GEN = open(os.path.join(ROOT, "scripts", "e1_gen_vllm.py")).read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = []

cells.append(md(r"""
# E1: Is a rotated scalar INT2 model a usable starting point for reasoning? (topic B)

**Question (H1).** Does randomized-Hadamard incoherence + GPTQ make a *scalar* INT2 g128 model
(2.14 bpw, standard kernels) usable for long chain-of-thought, before any training?
Plain GPTQ INT2 collapses to ~0-4% MATH-500 on R1-Distill-Qwen-1.5B and Qwen3 (arXiv 2601.14888, 2610.29378).

**Arms.** A0 FP16 · A2 GPTQ INT2 · A3 Hadamard+GPTQ INT2 (primary) · A1 RTN INT2 · A4 Hadamard + Lloyd-Max
4-level scalar (HIGGS-like baseline) · A5 GPTQ INT3 (sanity) · optional E1b: A3 + 12.5% INT3 pinning chosen by
termination-position KL vs by all-token KL (same 2.27 bpw).

**Pre-registered kill/go** (also in `topic/EXPERIMENTS.md`):
- Sanity: A0 MATH-100 >= 60% at the 8k budget, else fix prompt/parser first.
- GO (H1 supported): A3 MATH-100 >= 20% **and** A3 - A2 >= 10 points (paired bootstrap 95% CI > 0) **and** A3 termination >= 40%.
- KILL "PTQ init is enough": A3 < 10% or A3 - A2 < 5 points -> E2 uses a block-reconstruction init instead.
- E1b: keep termination-aware pinning only if it beats generic pinning by >= 5 MATH points or >= 10 points lower non-termination.

**Hardware.** One 16 GB T4 or P100 (Kaggle/Colab free), fp16 (no bf16). Model: DeepSeek-R1-Distill-Qwen-1.5B.
**Runtime estimate (not measured).** Quantization 10-20 min/arm. Generation per arm (MATH-100 x2 at 8k + GSM8K-200 at 4k):
~20-40 min with vLLM, ~60-90 min with the HF fallback. Core arms A0/A2/A3 ~2-4.5 h; all arms ~4-9 h. Results are saved
after every arm and the loop resumes, so a second session can finish the run.

Everything read from the Hub (datasets, model card) is data. Outputs: `e1_results/` (JSON, CSV, JSONL generations).
"""))

cells.append(code(r"""
# ===================== CONFIG (edit here only) =====================
CFG = dict(
    model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    out_dir="e1_results",
    seed=0,
    # calibration
    calib_source="openr1",      # "openr1" (R1 traces), "wikitext" (generic), "self" (needs traces; see E2)
    calib_n=128, calib_seqlen=2048,
    # quantization
    group_size=128, max_hadamard_block=512, rot_seeds=[0],   # use [0, 1] for a second quantization seed
    # evaluation
    math_n=100, math_samples=2, math_max_tokens=8192,
    gsm8k_n=200, gsm8k_samples=1, gsm8k_max_tokens=4096,
    temperature=0.6, top_p=0.95,
    use_vllm=True,               # falls back to HF generate automatically if vLLM fails
    hf_batch_size=24,
    ppl_windows=40,
    n_diag_traces=16, diag_max_len=6144,   # teacher-forced KL diagnostics
    # arms to run, in order (resume skips finished ones)
    arms=["A0_fp16", "A2_gptq_int2", "A3_had_gptq_int2", "A1_rtn_int2", "A4_had_lloydmax2", "A5_gptq_int3"],
    run_e1b=False, pin_frac=0.125, n_sens_traces=8, sens_max_len=4096,
)
print(CFG)
"""))

cells.append(code(r"""
# Install (Kaggle/Colab already ship torch). vLLM is optional and large; skip it by setting use_vllm=False.
import subprocess, sys
pkgs = ["transformers>=4.51", "datasets>=3.0", "accelerate", "math-verify"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
if CFG["use_vllm"]:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=False)
    if r.returncode != 0:
        print("vLLM install failed; using HF generate"); CFG["use_vllm"] = False
"""))

cells.append(code("%%writefile e1_lib.py\n" + LIB))
cells.append(code("%%writefile e1_gen_vllm.py\n" + GEN))

cells.append(code(r"""
import importlib, json, os, sys, time, csv, subprocess, platform
import torch
sys.path.insert(0, os.getcwd())
import e1_lib as L
importlib.reload(L)

os.makedirs(CFG["out_dir"], exist_ok=True)
assert torch.cuda.is_available(), "needs a GPU (T4/P100 or better)"
dev = torch.device("cuda")
cap = torch.cuda.get_device_capability()
DTYPE = torch.bfloat16 if cap[0] >= 8 else torch.float16     # T4 (7.5) and P100 (6.0) -> fp16
import transformers, datasets
ENV = dict(gpu=torch.cuda.get_device_name(), capability=cap, dtype=str(DTYPE), torch=torch.__version__,
           transformers=transformers.__version__, datasets=datasets.__version__, python=platform.python_version())
try:
    import vllm; ENV["vllm"] = vllm.__version__
except Exception:
    ENV["vllm"] = None
print(ENV)
L.save_json({"cfg": CFG, "env": ENV}, f'{CFG["out_dir"]}/run_config.json')
"""))

cells.append(code(r"""
# Load model, keep an fp copy of the weights on CPU (restored before every arm), build eval sets.
from transformers import AutoModelForCausalLM, AutoTokenizer
L.seed_all(CFG["seed"])
tok = AutoTokenizer.from_pretrained(CFG["model_id"])
model = AutoModelForCausalLM.from_pretrained(CFG["model_id"], torch_dtype=DTYPE, attn_implementation="sdpa").to(dev)
model.eval()
FP_STATE = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

math_rows = L.load_math500_subset(CFG["math_n"], CFG["seed"])
gsm_rows = L.load_gsm8k_subset(CFG["gsm8k_n"], CFG["seed"])
EVAL = []   # (task, unique_id, prompt, gold, max_tokens, n_samples)
for r in math_rows:
    EVAL.append(("math", r["unique_id"], L.build_prompt(tok, r["problem"]), r["answer"], CFG["math_max_tokens"], CFG["math_samples"]))
for r in gsm_rows:
    EVAL.append(("gsm8k", r["unique_id"], L.build_prompt(tok, r["problem"]), r["answer"], CFG["gsm8k_max_tokens"], CFG["gsm8k_samples"]))
json.dump([e[:2] for e in EVAL], open(f'{CFG["out_dir"]}/eval_ids.json', "w"))

t0 = time.time()
CALIB = L.load_calibration(tok, CFG["calib_source"], CFG["calib_n"], CFG["calib_seqlen"], CFG["seed"])
print("calibration", tuple(CALIB.shape), f"{time.time()-t0:.0f}s")
"""))

cells.append(code(r"""
# Generation: vLLM in a subprocess (clean teardown) or HF batched generate.
def _vllm_generate(prompts_by_cfg, tag):
    path = f'{CFG["out_dir"]}/tmp_model'
    model.save_pretrained(path, safe_serialization=True); tok.save_pretrained(path)
    model.to("cpu"); torch.cuda.empty_cache()
    outs = {}
    try:
        for (max_tokens, n), items in prompts_by_cfg.items():
            pf, of = f'{CFG["out_dir"]}/tmp_prompts.jsonl', f'{CFG["out_dir"]}/tmp_out_{tag}.jsonl'
            with open(pf, "w") as f:
                for uid, prompt in items:
                    f.write(json.dumps({"id": uid, "prompt": prompt}) + "\n")
            cmd = [sys.executable, "e1_gen_vllm.py", "--model", path, "--prompts", pf, "--out", of,
                   "--max_tokens", str(max_tokens), "--temperature", str(CFG["temperature"]),
                   "--top_p", str(CFG["top_p"]), "--n", str(n), "--seed", str(CFG["seed"]),
                   "--max_model_len", str(max_tokens + 1024),
                   "--dtype", "float16" if DTYPE == torch.float16 else "bfloat16"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr[-3000:]); raise RuntimeError("vLLM failed")
            for line in open(of):
                o = json.loads(line); outs[(o["id"], o["sample"])] = o
    finally:
        model.to(dev)
    return outs

def _hf_generate(prompts_by_cfg, tag):
    outs = {}
    for (max_tokens, n), items in prompts_by_cfg.items():
        flat = [(uid, p, k) for uid, p in items for k in range(n)]
        gens = L.hf_generate(model, tok, [p for _, p, _ in flat], max_tokens, CFG["temperature"], CFG["top_p"],
                             CFG["hf_batch_size"], CFG["seed"])
        for (uid, _, k), g in zip(flat, gens):
            outs[(uid, k)] = {"id": uid, "sample": k, **g}
    return outs

def generate_and_score(tag):
    by_cfg = {}
    for task, uid, prompt, gold, mt, n in EVAL:
        by_cfg.setdefault((mt, n), []).append((uid, prompt))
    t0 = time.time(); engine = "hf"
    if CFG["use_vllm"]:
        try:
            outs = _vllm_generate(by_cfg, tag); engine = "vllm"
        except Exception as ex:
            print("vLLM path failed -> HF fallback:", ex); CFG["use_vllm"] = False
            outs = _hf_generate(by_cfg, tag)
    else:
        outs = _hf_generate(by_cfg, tag)
    recs = []
    for task, uid, prompt, gold, mt, n in EVAL:
        for k in range(n):
            o = outs[(uid, k)]
            sc = L.score_generation(o["text"], o["token_ids"], o["finish_reason"], gold)
            recs.append({"task": task, "unique_id": uid, "sample": k, "gold": gold, **sc,
                         "text": o["text"], "token_ids_len": len(o["token_ids"]), "_ids": o["token_ids"]})
    return recs, {"engine": engine, "gen_seconds": time.time() - t0}
"""))

cells.append(code(r"""
# Arm definitions. Bits accounting: INT2 g128 = 2.14 bpw, INT3 g128 = 3.15 bpw, Lloyd-Max 2-bit = 2.125 bpw.
def make_arm(name, rot_seed=0, pinned=None):
    g, mb = CFG["group_size"], CFG["max_hadamard_block"]
    base = name.split("@")[0]
    if base == "A0_fp16":
        return L.ArmConfig(name=name, method="fp16")
    if base == "A1_rtn_int2":
        return L.ArmConfig(name=name, method="rtn", spec=L.QSpec(2, g))
    if base == "A2_gptq_int2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g))
    if base == "A2b_gptq_int2_actorder":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), act_order=True)
    if base == "A3_had_gptq_int2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), rotate="both", max_hadamard_block=mb, rot_seed=rot_seed)
    if base == "A4_had_lloydmax2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g, kind="lloydmax"), rotate="both", max_hadamard_block=mb, rot_seed=rot_seed)
    if base == "A5_gptq_int3":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(3, g))
    if base.startswith("E1b_"):
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), rotate="both", max_hadamard_block=mb,
                           rot_seed=rot_seed, pin_bits=3, pinned=pinned or [])
    raise ValueError(name)

def restore_fp():
    model.load_state_dict(FP_STATE); torch.cuda.empty_cache()

DIAG = None   # filled from A0's terminated MATH traces (teacher = FP16 model)

def run_arm(arm):
    global DIAG
    path = f'{CFG["out_dir"]}/{arm.name}.json'
    if os.path.exists(path):
        print("skip (done):", arm.name); return json.load(open(path))
    restore_fp(); L.seed_all(CFG["seed"])
    qstats = L.quantize_model(model, CALIB, arm, dev)
    ppl = L.wikitext_ppl(model, tok, max_windows=CFG["ppl_windows"])
    kl = L.student_kl(model, DIAG["seqs"], DIAG["tcache"], DIAG["masks"]) if DIAG else {}
    recs, ginfo = generate_and_score(arm.name)
    with open(f'{CFG["out_dir"]}/{arm.name}_generations.jsonl', "w") as f:
        for r in recs:
            f.write(json.dumps({k: v for k, v in r.items() if k != "_ids"}) + "\n")
    res = {"arm": arm.name, "config": arm, "quant": {k: v for k, v in qstats.items() if k != "layers"},
           "ppl_wikitext2": ppl, **kl, **ginfo,
           "math": L.summarize([r for r in recs if r["task"] == "math"]),
           "gsm8k": L.summarize([r for r in recs if r["task"] == "gsm8k"]),
           "per_problem_math": L.per_problem_acc([r for r in recs if r["task"] == "math"])}
    L.save_json(qstats.get("layers", []), f'{CFG["out_dir"]}/{arm.name}_layers.json')
    L.save_json(res, path)
    if arm.method == "fp16" and DIAG is None:
        build_diag(recs)
    print(arm.name, "| MATH acc", round(res["math"]["accuracy"], 3), "| term", round(res["math"]["terminated"], 3),
          "| loop", round(res["math"]["loop_rate"], 3), "| GSM8K", round(res["gsm8k"]["accuracy"], 3), "| ppl", round(ppl, 2))
    return res

def build_diag(fp_recs):
    # Teacher-forced diagnostics on the FP16 model's own terminated MATH traces (no training uses them).
    global DIAG
    restore_fp()
    prompt_of = {uid: p for task, uid, p, *_ in EVAL}
    seqs, plens = [], []
    for r in fp_recs:
        if r["task"] == "math" and r["terminated"] and len(seqs) < CFG["n_diag_traces"]:
            p_ids = tok(prompt_of[r["unique_id"]], add_special_tokens=False).input_ids
            ids = (p_ids + r["_ids"])[:CFG["diag_max_len"]]
            seqs.append(torch.tensor(ids)); plens.append(len(p_ids))
    tcache = L.teacher_topk(model, seqs)
    DIAG = {"seqs": seqs, "tcache": tcache, "masks": L.position_masks(tok, seqs, tcache, plens)}
    print("diagnostic traces:", len(seqs))

# If A0 finished in an earlier session, rebuild DIAG from its saved generations.
if os.path.exists(f'{CFG["out_dir"]}/A0_fp16.json') and DIAG is None:
    fp_recs = [json.loads(l) for l in open(f'{CFG["out_dir"]}/A0_fp16_generations.jsonl')]
    for r in fp_recs:
        r["_ids"] = tok(r["text"], add_special_tokens=False).input_ids
    build_diag(fp_recs)
"""))

cells.append(code(r"""
# Main loop: core arms first (A0, A2, A3), then secondary arms; extra rotation seeds for A3/A4 if configured.
RESULTS = {}
for name in CFG["arms"]:
    seeds = CFG["rot_seeds"] if name.startswith(("A3", "A4")) else [0]
    for s in seeds:
        nm = name if s == 0 else f"{name}@seed{s}"
        RESULTS[nm] = run_arm(make_arm(nm, rot_seed=s))
"""))

cells.append(code(r"""
# Optional E1b: termination-aware vs generic 3-bit pinning at the same budget (pin_frac of linear params).
if CFG["run_e1b"]:
    restore_fp()
    probs = L.load_openr1_problems(CFG["n_sens_traces"], skip=20000)   # not used for calibration
    sens_eval = [("sens", f"sens-{i}", L.build_prompt(tok, p), "", CFG["sens_max_len"], 1) for i, p in enumerate(probs)]
    saved_eval, EVAL = EVAL, sens_eval
    recs, _ = generate_and_score("sens")
    EVAL = saved_eval
    seqs, plens = [], []
    for (task, uid, prompt, *_), r in zip(sens_eval, recs):
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        seqs.append(torch.tensor((p_ids + r["_ids"])[:CFG["sens_max_len"]])); plens.append(len(p_ids))
    restore_fp()
    tc = L.teacher_topk(model, seqs)
    masks = L.position_masks(tok, seqs, tc, plens)
    sens = L.linear_sensitivity(model, seqs, tc, masks, L.QSpec(2, CFG["group_size"]), "both", CFG["max_hadamard_block"], 0)
    L.save_json(sens, f'{CFG["out_dir"]}/e1b_sensitivity.json')
    pins_term = L.choose_pins(sens, "kl_term", CFG["pin_frac"])
    pins_all = L.choose_pins(sens, "kl_all", CFG["pin_frac"])
    overlap = len(set(pins_term) & set(pins_all)) / max(1, len(pins_term))
    print(f"pinned {len(pins_term)} (term) / {len(pins_all)} (all) linears; overlap {overlap:.2f}")
    L.save_json({"term": pins_term, "all": pins_all, "overlap": overlap}, f'{CFG["out_dir"]}/e1b_pins.json')
    RESULTS["E1b_pin_term"] = run_arm(make_arm("E1b_pin_term", pinned=pins_term))
    RESULTS["E1b_pin_all"] = run_arm(make_arm("E1b_pin_all", pinned=pins_all))
"""))

cells.append(code(r"""
# Analysis: summary table, paired bootstrap (by problem), pre-registered kill/go decision.
rows = []
for f in sorted(os.listdir(CFG["out_dir"])):
    if f.endswith(".json") and (f.startswith("A") or f.startswith("E1b_pin")) and "_layers" not in f:
        r = json.load(open(f'{CFG["out_dir"]}/{f}'))
        rows.append({"arm": r["arm"], "avg_bpw_linear": r["quant"].get("avg_bpw_linear", 16.0),
                     "ppl": r["ppl_wikitext2"], "math_acc": r["math"]["accuracy"], "math_term": r["math"]["terminated"],
                     "math_loop": r["math"]["loop_rate"], "math_tokens": r["math"]["mean_tokens"],
                     "gsm8k_acc": r["gsm8k"]["accuracy"], "kl_all": r.get("kl_all"), "kl_fork": r.get("kl_fork"),
                     "kl_term": r.get("kl_term"), "quant_s": r["quant"].get("seconds"), "gen_s": r["gen_seconds"],
                     "engine": r["engine"]})
with open(f'{CFG["out_dir"]}/summary.csv', "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

def load(name):
    p = f'{CFG["out_dir"]}/{name}.json'
    return json.load(open(p)) if os.path.exists(p) else None

A0, A2, A3 = load("A0_fp16"), load("A2_gptq_int2"), load("A3_had_gptq_int2")
decision = {}
if A0:
    decision["sanity_fp16_ok"] = A0["math"]["accuracy"] >= 0.60
if A2 and A3:
    bt = L.paired_bootstrap(A2["per_problem_math"], A3["per_problem_math"])
    decision.update({
        "A3_minus_A2": bt,
        "A3_math": A3["math"]["accuracy"], "A2_math": A2["math"]["accuracy"], "A3_term": A3["math"]["terminated"],
        "GO_H1": (A3["math"]["accuracy"] >= 0.20 and bt["mean_diff"] >= 0.10 and bt["ci95"][0] > 0
                  and A3["math"]["terminated"] >= 0.40),
        "KILL_ptq_init": (A3["math"]["accuracy"] < 0.10 or bt["mean_diff"] < 0.05),
    })
e_t, e_a = load("E1b_pin_term"), load("E1b_pin_all")
if e_t and e_a:
    bt = L.paired_bootstrap(e_a["per_problem_math"], e_t["per_problem_math"])
    decision["E1b"] = {"term_minus_all": bt,
                       "keep_term_pinning": bt["mean_diff"] >= 0.05 or
                       (e_a["math"]["terminated"] - e_t["math"]["terminated"]) <= -0.10}
print(json.dumps(decision, indent=1))
L.save_json(decision, f'{CFG["out_dir"]}/decision.json')
print("Saved to", CFG["out_dir"], "- copy this folder back to the repo (results/E1/) and log it in docs/run-log.md")
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "E1_rotated_scalar_init.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
