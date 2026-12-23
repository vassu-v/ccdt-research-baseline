"""E1 runner: prepare data once, then run one process per arm, one arm per GPU.

  python e1_run.py                      orchestrate the stage in e1_params.json (default: smoke)
  python e1_run.py --stage core         same, explicit stage
  python e1_run.py --worker ARM         (internal) quantize, evaluate and save one arm

Stages: smoke (about the first half hour; measures speed), core (A0, A2, A3: the
pre-registered kill/go), extra (A1, A4, A5, A3 seed 1), e1b (pinning).
Everything is saved as it happens. A finished arm (<out_dir>/<arm>.json) is skipped;
a half-generated arm keeps its finished sequences.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

import torch

import e1_lib as L

BASE = dict(
    model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    out_dir="e1_results",
    seed=0,
    calib_source="openr1", calib_n=128, calib_seqlen=2048,
    group_size=128, max_hadamard_block=512,
    math_n=100, math_samples=2, math_max_tokens=8192,
    gsm8k_n=200, gsm8k_samples=1, gsm8k_max_tokens=4096,
    temperature=0.6, top_p=0.95, batch_size=24, loop_stop=True,
    ppl_windows=40,
    n_diag_traces=16, diag_max_len=6144,
    pin_frac=0.125, n_sens_traces=8, sens_max_len=6144,
    budget_hours=10.0,
)
STAGES = {
    "smoke": dict(arms=["A0_fp16", "A3_had_gptq_int2"], math_n=24, math_samples=1, math_max_tokens=4096,
                  gsm8k_n=0, ppl_windows=4, n_diag_traces=2, diag_max_len=2048, budget_hours=1.5),
    "core": dict(arms=["A3_had_gptq_int2", "A2_gptq_int2", "A0_fp16"]),   # the deciding arm first
    "extra": dict(arms=["A1_rtn_int2", "A4_had_lloydmax2", "A5_gptq_int3", "A3_had_gptq_int2@seed1",
                         "A2_gptq_int2@noact", "A3_had_gptq_int2@noact"]),
    "e1b": dict(arms=["E1b_pin_term", "E1b_pin_all"]),
}


def load_cfg(stage=None, params="e1_params.json") -> dict:
    over = json.load(open(params)) if os.path.exists(params) else {}
    stage = stage or over.get("stage", "smoke")
    cfg = {**BASE, **STAGES[stage], **over, "stage": stage}
    os.makedirs(os.path.join(cfg["out_dir"], "data"), exist_ok=True)
    return cfg


def path(cfg, *parts) -> str:
    return os.path.join(cfg["out_dir"], *parts)


def fingerprint(cfg, files) -> str:
    """Hash of the code and every protocol setting. A result made under another one is redone."""
    skip = ("fingerprint", "budget_hours", "out_dir", "batch_size", "stage", "arms", "test", "delete_start_cache")
    h = hashlib.sha1(json.dumps({k: v for k, v in sorted(cfg.items()) if k not in skip}).encode())
    for f in files:
        with open(f, "rb") as g:
            h.update(g.read())
    return h.hexdigest()[:12]


def done(cfg, name) -> bool:
    f = path(cfg, f"{name}.json")
    if not os.path.exists(f):
        return False
    with open(f) as g:
        return json.load(g).get("fingerprint") == cfg.get("fingerprint")


def make_arm(cfg, name, pinned=None) -> L.ArmConfig:
    g, mb = cfg["group_size"], cfg["max_hadamard_block"]
    base, _, tag = name.partition("@")
    rs = int(tag[4:]) if tag.startswith("seed") else 0
    act = dict(act_order=False) if tag == "noact" else {}
    rot = dict(rotate="both", max_hadamard_block=mb, rot_seed=rs)
    if base == "A0_fp16":
        return L.ArmConfig(name=name, method="fp16")
    if base == "A1_rtn_int2":
        return L.ArmConfig(name=name, method="rtn", spec=L.QSpec(2, g))
    if base == "A2_gptq_int2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), **act)
    if base == "A3_had_gptq_int2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), **rot, **act)
    if base == "A4_had_lloydmax2":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g, kind="lloydmax"), **rot)
    if base == "A5_gptq_int3":
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(3, g))
    if base.startswith("E1b_"):
        return L.ArmConfig(name=name, method="gptq", spec=L.QSpec(2, g), pin_bits=3, pinned=pinned or [], **rot)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# Model and data
# ----------------------------------------------------------------------------

def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        cap = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16     # T4 (7.5): fp16
    else:
        dev, dtype = torch.device("cpu"), torch.float32               # tests only
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], torch_dtype=dtype, attn_implementation="sdpa")
    return model.to(dev).eval(), tok, dev


def eos_ids(model, tok) -> set:
    e = getattr(model.generation_config, "eos_token_id", None)
    ids = set(e if isinstance(e, list) else [e]) | {tok.eos_token_id}
    return {i for i in ids if i is not None}


def prepare(cfg):
    """Eval set, calibration windows and FP16 diagnostic traces (same for every arm)."""
    ev = path(cfg, "data", "eval.json")
    cal = path(cfg, "data", "calib.pt")
    dg = path(cfg, "data", "diag.json")
    if all(os.path.exists(p) for p in (ev, cal, dg)):
        return
    keep = {p: open(p, "rb").read() for p in (ev, dg) if os.path.exists(p)}   # restored from a session
    L.seed_all(cfg["seed"])
    model, tok, dev = load_model(cfg)
    rows = []
    for r in L.load_math500_subset(cfg["math_n"], cfg["seed"]):
        rows.append(dict(task="math", uid=r["unique_id"], prompt=L.build_prompt(tok, r["problem"]),
                         gold=r["answer"], max_new=cfg["math_max_tokens"], n=cfg["math_samples"]))
    if cfg["gsm8k_n"]:
        for r in L.load_gsm8k_subset(cfg["gsm8k_n"], cfg["seed"]):
            rows.append(dict(task="gsm8k", uid=r["unique_id"], prompt=L.build_prompt(tok, r["problem"]),
                             gold=r["answer"], max_new=cfg["gsm8k_max_tokens"], n=cfg["gsm8k_samples"]))
    L.save_json(rows, ev)
    torch.save(L.load_calibration(tok, cfg["calib_source"], cfg["calib_n"], cfg["calib_seqlen"], cfg["seed"]), cal)
    # Diagnostic traces come from training problems, so no test problem is reused.
    probs = L.load_openr1_problems(2 * cfg["n_diag_traces"], skip=20000)
    reqs = [dict(key=i, prompt=L.build_prompt(tok, p), max_new=cfg["diag_max_len"]) for i, p in enumerate(probs)]
    out = {}
    L.generate_continuous(model, tok, reqs, cfg["temperature"], cfg["top_p"], cfg["batch_size"], cfg["seed"],
                          lambda r: out.__setitem__(r["key"], r["token_ids"]), eos_ids=eos_ids(model, tok))
    diag = []
    for r in reqs:
        p_ids = tok(r["prompt"], add_special_tokens=False).input_ids
        diag.append(dict(ids=(p_ids + out[r["key"]])[:cfg["diag_max_len"]], prompt_len=len(p_ids)))
    end = tok.convert_tokens_to_ids("</think>")
    diag.sort(key=lambda d: end not in d["ids"])          # finished traces first (stable)
    L.save_json(diag[:cfg["n_diag_traces"]], dg)
    for p, b in keep.items():
        with open(p, "wb") as f:
            f.write(b)


# ----------------------------------------------------------------------------
# One arm
# ----------------------------------------------------------------------------

def teacher_cache(cfg, model, tok, traces):
    seqs = [torch.tensor(d["ids"]) for d in traces]
    tc = L.teacher_topk(model, seqs, k=min(64, model.config.vocab_size))
    return seqs, tc, L.position_masks(tok, seqs, tc, [d["prompt_len"] for d in traces])


def find_pins(cfg, model, tok) -> dict:
    """E1b: linears ranked by KL damage at termination positions vs all positions."""
    f = path(cfg, "e1b_pins.json")
    if not os.path.exists(f):
        traces = json.load(open(path(cfg, "data", "diag.json")))[:cfg["n_sens_traces"]]
        traces = [dict(ids=d["ids"][:cfg["sens_max_len"]], prompt_len=d["prompt_len"]) for d in traces]
        seqs, tc, masks = teacher_cache(cfg, model, tok, traces)
        if not any(bool(m.any()) for m in masks["term"]):
            raise RuntimeError("no termination positions in the sensitivity traces")
        sens = L.linear_sensitivity(model, seqs, tc, masks, L.QSpec(2, cfg["group_size"]), "both",
                                    cfg["max_hadamard_block"], 0)
        term = L.choose_pins(sens, "kl_term", cfg["pin_frac"])
        al = L.choose_pins(sens, "kl_all", cfg["pin_frac"])
        L.save_json(sens, path(cfg, "e1b_sensitivity.json"))
        L.save_json(dict(term=term, all=al, overlap=len(set(term) & set(al)) / max(1, len(term))), f)
    return json.load(open(f))


def read_jsonl(f):
    out = []
    if os.path.exists(f):
        for line in open(f):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:      # half-written last line of a killed run
                pass
    return out


def worker(cfg, name, deadline=None):
    res_path = path(cfg, f"{name}.json")
    if done(cfg, name):
        print("skip (done):", name)
        return
    L.seed_all(cfg["seed"])
    model, tok, dev = load_model(cfg)
    pinned = None
    if name.startswith("E1b_"):
        pinned = find_pins(cfg, model, tok)["term" if name.endswith("term") else "all"]
    arm = make_arm(cfg, name, pinned)
    calib = torch.load(path(cfg, "data", "calib.pt"))
    traces = json.load(open(path(cfg, "data", "diag.json")))
    seqs, tc, masks = teacher_cache(cfg, model, tok, traces)          # FP weights: teacher
    qstats = L.quantize_model(model, calib, arm, dev)
    with torch.no_grad():                                             # fp16 overflow check
        if not torch.isfinite(model(calib[:1].to(dev), use_cache=False).logits).all():
            raise RuntimeError(f"{name}: non-finite logits after quantization (fp16 overflow?)")
    ppl = L.wikitext_ppl(model, tok, max_windows=cfg["ppl_windows"])
    kl = L.student_kl(model, seqs, tc, masks)
    print(name, "quantized in", round(qstats.get("seconds", 0)), "s | ppl", round(ppl, 2), kl, flush=True)

    rows = json.load(open(path(cfg, "data", "eval.json")))
    by_key = {(r["task"], r["uid"], k): r for r in rows for k in range(r["n"])}
    gen_path = path(cfg, f"{name}_generations.jsonl")
    fp = cfg.get("fingerprint")
    have = {(g["task"], g["unique_id"], g["sample"]) for g in read_jsonl(gen_path) if g.get("fp") == fp}
    t0, bs = time.time(), cfg["batch_size"]
    with open(gen_path, "a+") as f:
        if f.tell() > 0:                      # a killed run can leave half a line: start a new one
            with open(gen_path, "rb") as g:
                g.seek(-1, os.SEEK_END)
                if g.read(1) != b"\n":
                    f.write("\n")

        def on_finish(o):
            task, uid, k = o["key"]
            gold = by_key[o["key"]]["gold"]
            sc = L.score_generation(o["text"], o["token_ids"], o["finish_reason"], gold)
            f.write(json.dumps(dict(fp=fp, task=task, unique_id=uid, sample=k, gold=gold, finish_reason=o["finish_reason"],
                                    **sc, text=o["text"])) + "\n")
            f.flush()
            have.add(o["key"])

        while True:
            reqs = [dict(key=key, prompt=r["prompt"], max_new=r["max_new"]) for key, r in by_key.items()
                    if key not in have]
            if not reqs or (deadline and time.time() > deadline):
                break
            try:
                L.generate_continuous(model, tok, reqs, cfg["temperature"], cfg["top_p"], bs, cfg["seed"] + len(have),
                                      on_finish, eos_ids=eos_ids(model, tok), loop_stop=cfg["loop_stop"],
                                      deadline=deadline)
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                bs //= 2
                torch.cuda.empty_cache()
                print("out of memory: batch size ->", bs, flush=True)

    recs = list({(g["task"], g["unique_id"], g["sample"]): g for g in read_jsonl(gen_path)
                 if g.get("fp") == fp and (g["task"], g["unique_id"], g["sample"]) in by_key}.values())
    if len(recs) < len(by_key):
        print(f"{name}: stopped at {len(recs)}/{len(by_key)} sequences (time budget); not finalised")
        return
    math_recs = [r for r in recs if r["task"] == "math"]
    for r in recs:
        r["n_tokens"] = int(r["n_tokens"])
    L.save_json(qstats.get("layers", []), path(cfg, f"{name}_layers.json"))
    L.save_json(dict(
        arm=name, fingerprint=fp, config=arm, model_id=cfg["model_id"],
        quant={k: v for k, v in qstats.items() if k != "layers"},
        ppl_wikitext2=ppl, **kl, gen_seconds=time.time() - t0, batch_size=bs,
        gen_tokens=sum(r["n_tokens"] for r in recs),
        math=L.summarize(math_recs),
        gsm8k=L.summarize([r for r in recs if r["task"] == "gsm8k"]),
        per_problem_math=L.per_problem_acc(math_recs),
        protocol={k: cfg[k] for k in ("math_n", "math_samples", "math_max_tokens", "gsm8k_n", "gsm8k_max_tokens",
                                      "temperature", "top_p", "loop_stop", "seed", "calib_source")},
    ), res_path)


# ----------------------------------------------------------------------------
# Orchestration and analysis
# ----------------------------------------------------------------------------

def run_arms(cfg, arms, script=None, deadline=None):
    start = time.time()
    deadline = deadline or start + cfg["budget_hours"] * 3600
    gpus = list(range(torch.cuda.device_count())) or [None]
    queue = [a for a in arms if not done(cfg, a)]
    running, failed = {}, []
    os.makedirs(path(cfg, "logs"), exist_ok=True)
    params = path(cfg, "data", "cfg.json")
    L.save_json(cfg, params)
    while queue or running:
        for g in gpus:
            if g in running or not queue or time.time() > deadline - 1800:
                continue
            name = queue.pop(0)
            env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            if g is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            log = open(path(cfg, "logs", f"{name}.log"), "a")
            cmd = [sys.executable, "-u", os.path.abspath(script or __file__), "--worker", name, "--params", params,
                   "--deadline", str(deadline)]
            running[g] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
            print(f"[{(time.time() - start) / 60:5.1f} min] start {name} on GPU {g}", flush=True)
        if not running:
            break
        time.sleep(1 if cfg.get("test") else 20)
        for g, (name, proc, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[g]
            print(f"[{(time.time() - start) / 60:5.1f} min] {name} exit code {proc.returncode}", flush=True)
            if proc.returncode != 0:
                failed.append(name)
                print(open(path(cfg, "logs", f"{name}.log")).read()[-3000:])
    if queue:
        print("not started (time budget):", queue)
    if failed:
        print("FAILED:", failed)
    return failed


def analyse(cfg):
    res = {}
    for f in sorted(os.listdir(cfg["out_dir"])):
        if f.endswith(".json") and f.startswith(("A", "E1b_pin")) and "_layers" not in f:
            r = json.load(open(path(cfg, f)))
            if r.get("fingerprint") == cfg.get("fingerprint"):
                res[f[:-5]] = r
    if not res:
        print("no finished arms")
        return {}
    rows = [dict(arm=n, bpw=r["quant"].get("avg_bpw_linear", 16.0), ppl=r["ppl_wikitext2"],
                 math_acc=r["math"]["accuracy"], math_term=r["math"]["terminated"], math_loop=r["math"]["loop_rate"],
                 math_tokens=r["math"]["mean_tokens"], gsm8k_acc=r["gsm8k"]["accuracy"] if r["gsm8k"]["n"] else None,
                 kl_all=r.get("kl_all"), kl_term=r.get("kl_term"), quant_s=r["quant"].get("seconds"),
                 gen_s=r["gen_seconds"], gen_tokens=r["gen_tokens"]) for n, r in res.items()]
    with open(path(cfg, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    d = {"stage": cfg["stage"]}
    a0, a2, a3 = (res.get(n) for n in ("A0_fp16", "A2_gptq_int2", "A3_had_gptq_int2"))
    if cfg["stage"] == "smoke":
        # projection for the core stage from measured speed: looping arms cost the most
        speeds = [r["gen_tokens"] / max(1.0, r["gen_seconds"]) for r in res.values()]
        quants = [r["quant"].get("seconds", 0) for r in res.values()]
        core = STAGES["core"]
        worst = 200 * 6000 + 200 * 1500                       # assumed tokens per arm, not measured
        d["measured_tok_per_s"] = speeds
        d["projected_core_gpu_hours"] = len(core["arms"]) * (worst / min(speeds) + max(quants) + 600) / 3600
        d["note"] = "smoke numbers (8 problems) are a plumbing check, not evidence about H1"
    else:
        if a0:
            d["sanity_fp16_ok"] = a0["math"]["accuracy"] >= 0.60
        plain = res.get("A2_gptq_int2@noact")
        if a2 and plain and plain["math"]["accuracy"] > a2["math"]["accuracy"]:
            a2, d["baseline"] = plain, "A2_gptq_int2@noact"
        if a2 and a3:
            bt = L.paired_bootstrap(a2["per_problem_math"], a3["per_problem_math"])
            d.update(A3_minus_A2=bt, A3_math=a3["math"]["accuracy"], A2_math=a2["math"]["accuracy"],
                     A3_term=a3["math"]["terminated"],
                     GO_H1=(a3["math"]["accuracy"] >= 0.20 and bt["mean_diff"] >= 0.10 and bt["ci95"][0] > 0
                            and a3["math"]["terminated"] >= 0.40),
                     KILL_ptq_init=(a3["math"]["accuracy"] < 0.10 or bt["mean_diff"] < 0.05))
            if not d.get("sanity_fp16_ok"):
                d["GO_H1"] = d["KILL_ptq_init"] = None        # do not read quantized arms
        t, al = res.get("E1b_pin_term"), res.get("E1b_pin_all")
        if t and al:
            bt = L.paired_bootstrap(al["per_problem_math"], t["per_problem_math"])
            d["E1b"] = dict(term_minus_all=bt, keep_term_pinning=bt["mean_diff"] >= 0.05 or
                            al["math"]["terminated"] - t["math"]["terminated"] <= -0.10 + 1e-9)
    print(json.dumps(d, indent=1))
    L.save_json(d, path(cfg, "decision.json"))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--params", default="e1_params.json")
    ap.add_argument("--worker")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--pins", action="store_true")
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.stage, a.params)
    if a.worker:
        return worker(cfg, a.worker, a.deadline)
    if a.prepare:
        return prepare(cfg)
    if a.pins:
        model, tok, _ = load_model(cfg)
        return find_pins(cfg, model, tok)
    deadline = time.time() + cfg["budget_hours"] * 3600
    assert L.answers_match("\\frac{1}{2}", "0.5"), "answer checker is not working (math-verify)"
    cfg["fingerprint"] = fingerprint(cfg, [L.__file__, os.path.join(os.path.dirname(L.__file__), "e1_run.py")])
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env), path(cfg, f"run_config_{cfg['stage']}.json"))
    print(env)
    if not all(os.path.exists(path(cfg, "data", n)) for n in ("eval.json", "calib.pt", "diag.json")):
        params = path(cfg, "data", "cfg.json")
        L.save_json(cfg, params)
        # separate process, so the orchestrator never holds GPU memory
        subprocess.run([sys.executable, os.path.abspath(__file__), "--prepare", "--params", params], check=True)
    if cfg["stage"] == "e1b" and not os.path.exists(path(cfg, "e1b_pins.json")):
        L.save_json(cfg, path(cfg, "data", "cfg.json"))
        subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--pins", "--params",
                        path(cfg, "data", "cfg.json")], check=True)
    failed = run_arms(cfg, cfg["arms"], deadline=deadline)
    analyse(cfg)
    if failed:
        raise SystemExit(f"arms failed: {failed}")


if __name__ == "__main__":
    main()
