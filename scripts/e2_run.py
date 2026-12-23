"""E2, arm ON of the staged plan (topic/reviews/method_redteam_and_e2_plan.md, section 2):
on-policy distillation of the group scales and RMSNorm gains of Qwen3-1.7B W2, starting from
the public calibrated checkpoint. Not built here: the FULL (all latents) arm.

  python e2_run.py                  prepare, theta-LR sweep, train, evaluate, gates
  python e2_run.py --phase NAME     (internal) prepare | sweep | train
  python e2_run.py --worker ARM     (internal) evaluate ON, ON_meantheta or ON_half

Everything restartable lives in <out_dir>. A later Kaggle session attaches an earlier one's
output as input (kernel_sources in the kaggle/*.json) and this script copies it back.
The evaluation uses the same MATH subset, sampling settings and seed as s1_run.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import torch

import e1_lib as L
import e1_run as E
import e2_scale_opd as E2
import s1_run as S

SHARED = ("model_id", "start_id", "onq_id", "group_size", "seed", "math_n", "math_max_tokens", "temperature", "top_p",
          "batch_size", "loop_stop")
CFG = dict(
    {k: S.CFG[k] for k in SHARED},
    out_dir="e2_results",
    pack_path="/tmp/e2_pack.pt",          # codes of the start checkpoint; rebuilt each session, not an output
    input_dir="/kaggle/input",            # where attached kernel outputs appear
    require_resume=False,                 # fail instead of silently starting from zero
    budget_hours=11.0, margin_minutes=15, # from the first notebook cell; Kaggle stops a session at 12 h
    train_prompts_n=4000, train_prompts_skip=30000, sweep_pool=600,
    sweep_lrs=[3e-4, 1e-3, 3e-3], sweep_tokens=750_000, heldout_tokens=250_000, trace_max_new=8192,
    lr_theta=1e-3,                        # used only when sweep_lrs is empty
    train_tokens=3_400_000, half_n=100, probe_len=8192,
    # rollouts are sampled with the evaluation temperature and top-p (EXPERIMENTS.md 1.2: 0.6)
    train=dict(buffer=32, updates=8, lr_norm=1e-5, gen_batch=16, temperature=0.6, top_p=0.95,
               max_new_schedule=[[0, 2048], [8, 4096], [16, 8192]]),
    delete_start_cache=True,
    big_n=500,                            # final-eval problems when S1's gap is in the 15-30 point band
    s1_over={},                           # s1_run settings of the reference arms (tests only)
)
REFS = ["A_start", "A_onq", "A_refit"]
EPS = 1e-9                                # gate boundaries must not depend on float rounding
ARMS = ["ON", "ON_meantheta", "ON_half"]
# settings that may differ between sessions of one run
FREE = ("out_dir", "pack_path", "input_dir", "require_resume", "budget_hours", "margin_minutes", "train_tokens",
        "batch_size", "delete_start_cache", "probe_len", "test", "stage", "fingerprint", "big_n", "s1_over")


def load_cfg(params="e1_params.json") -> dict:
    over = json.load(open(params)) if os.path.exists(params) else {}
    over.pop("stage", None)
    cfg = {**CFG, **over, "train": {**CFG["train"], **over.get("train", {})}}
    unknown = set(cfg) - set(CFG) - {"test", "fingerprint"}
    assert not unknown, f"unknown settings: {unknown}"
    os.makedirs(os.path.join(cfg["out_dir"], "data"), exist_ok=True)
    return cfg


def run_fingerprint(cfg) -> str:
    here = os.path.dirname(os.path.abspath(L.__file__))
    fixed = {k: v for k, v in cfg.items() if k not in FREE}
    fixed["train"] = {k: v for k, v in cfg["train"].items() if k != "gen_batch"}
    return E.fingerprint(fixed, [os.path.join(here, f) for f in
                                 ("e1_lib.py", "e2_scale_opd.py", "s1_run.py", "e2_run.py")])


def data(cfg, name):
    return E.path(cfg, "data", name)


def read_json(f, default=None):
    if not os.path.exists(f):
        return default
    with open(f) as g:
        return json.load(g)


def write_json(obj, f):
    """Atomic, so a killed session never leaves half a file."""
    L.save_json(obj, f + ".tmp")
    os.replace(f + ".tmp", f)


# ----------------------------------------------------------------------------
# Resume across kernel versions
# ----------------------------------------------------------------------------

def restore(cfg, fp) -> None:
    """Copy the most advanced earlier run found under input_dir into out_dir."""
    mine = E.path(cfg, "e2_manifest.json")
    if not os.path.exists(mine):
        found = []
        for f in glob.glob(os.path.join(cfg["input_dir"], "**", "e2_manifest.json"), recursive=True):
            m = read_json(f, {})
            found.append((m.get("fingerprint") == fp, m.get("tokens", 0), f, m))
        if found:
            same, tokens, f, m = max(found)
            if not same:
                raise SystemExit(f"{f} was made by other code or settings ({m.get('fingerprint')} != {fp}); "
                                 "detach it or run the commit that made it")
            src = os.path.dirname(f)
            for root, _, files in os.walk(src):
                dst = os.path.join(cfg["out_dir"], os.path.relpath(root, src))
                os.makedirs(dst, exist_ok=True)
                for n in files:
                    shutil.copyfile(os.path.join(root, n), os.path.join(dst, n))   # inputs are read-only
            print(f"restored from {src}: {tokens} trained tokens", flush=True)
    m = read_json(mine)
    if m is None:
        if cfg["require_resume"]:
            seen = glob.glob(os.path.join(cfg["input_dir"], "*", "*"))[:20]
            raise SystemExit(f"require_resume, but no e2_manifest.json under {cfg['input_dir']} (found: {seen})")
        write_json(dict(fingerprint=fp, tokens=0), mine)
    elif m["fingerprint"] != fp:
        raise SystemExit(f"{mine} was made by other code or settings ({m['fingerprint']} != {fp})")


def trained_tokens(cfg) -> int:
    return read_json(E.path(cfg, "e2_manifest.json"), {}).get("tokens", 0)


def set_budget(cfg) -> None:
    """Record the token budget. Once the half-budget snapshot exists, the only change allowed is the one
    +50% extension of a finished budget; the snapshot taken at 3/4 of the old budget, which is half of
    the new one, then becomes the half-budget checkpoint."""
    path = E.path(cfg, "e2_manifest.json")
    m = read_json(path)
    old, new = m.get("budget"), cfg["train_tokens"]
    half = E.path(cfg, "on_half.pt")
    if old is not None and new != old and os.path.exists(half):
        if m.get("extended"):
            raise SystemExit(f"train_tokens {old} -> {new}: the one extension was already used")
        if m["tokens"] < old or abs(new - 1.5 * old) > 1:
            raise SystemExit(f"train_tokens {old} -> {new}: only +50% of a finished budget is allowed "
                             f"({m['tokens']} tokens trained)")
        shutil.copyfile(E.path(cfg, "on_34.pt"), half + ".tmp")
        os.replace(half + ".tmp", half)
        m["extended"] = True
    m["budget"] = new
    write_json(m, path)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def _words(s: str) -> list:
    return re.findall(r"[a-z0-9]+", s.lower())


def decontaminate(problems: list, held_out: list, n: int = 10) -> list:
    """Drop training problems equal to a test problem or sharing an n-word run with one."""
    def shingles(w):
        return {tuple(w)} if len(w) <= n else {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    bad = set()
    for p in held_out:
        bad |= shingles(_words(p))
    return [p for p in problems if _words(p) and not shingles(_words(p)) & bad]


def prepare(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if not os.path.exists(data(cfg, "eval.json")):                  # the rows of s1_run.prepare
        rows = [dict(task="math", uid=r["unique_id"], prompt=L.build_prompt(tok, r["problem"]), gold=r["answer"],
                     max_new=cfg["math_max_tokens"], n=1)
                for r in L.load_math500_subset(cfg["math_n"], cfg["seed"])]
        write_json(rows, data(cfg, "eval.json"))
    if not os.path.exists(data(cfg, "prompts.json")):
        probs = L.load_openr1_problems(cfg["train_prompts_n"], cfg["train_prompts_skip"])
        test = [r["problem"] for r in L.load_math500_subset(10 ** 9, cfg["seed"])]      # all 500
        clean = decontaminate(probs, test)
        print(f"training prompts: {len(clean)} kept of {len(probs)}", flush=True)
        assert len(clean) > cfg["sweep_pool"], "too few training prompts"
        write_json([L.build_prompt(tok, p) for p in clean], data(cfg, "prompts.json"))
    if not os.path.exists(cfg["pack_path"]):
        start_dir = S.checkpoint_dir(cfg["start_id"])
        state = S.read_state(start_dir)
        quant = S.start_codes(state, cfg["group_size"])
        rest = {k: v.clone() for k, v in state.items() if S.QKEY not in k and k[:-len(".weight")] not in quant}
        del state
        torch.save(dict(start=quant, rest=rest), cfg["pack_path"] + ".tmp")
        os.replace(cfg["pack_path"] + ".tmp", cfg["pack_path"])
        if cfg["delete_start_cache"] and not os.path.isdir(cfg["start_id"]):
            shutil.rmtree(os.path.dirname(os.path.dirname(start_dir)), ignore_errors=True)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

def check_finite(model, tok, dev, what):
    with torch.no_grad():
        x = torch.tensor([tok("Compute 17 * 23. " * 20).input_ids], device=dev)
        if not torch.isfinite(model(x, use_cache=False).logits).all():
            raise RuntimeError(f"{what}: non-finite logits (fp16 overflow?)")


def load_student(cfg):
    model, tok, dev = E.load_model(cfg)
    pack = torch.load(cfg["pack_path"])
    E2.build_student_from_codes(model, pack["start"], pack["rest"], cfg["group_size"], dev)
    check_finite(model, tok, dev, "start")
    return model, tok, dev


def load_pair(cfg):
    """(teacher, student, tok, dev, eos). With two GPUs the teacher goes on the second."""
    teacher, tok, dev = E.load_model(cfg)
    if torch.cuda.device_count() > 1:
        teacher.to("cuda:1")
    check_finite(teacher, tok, next(teacher.parameters()).device, "teacher")
    student = load_student(cfg)[0]
    return teacher, student, tok, dev, E.eos_ids(student, tok)


def make_optimizer(params, lr_theta, lr_norm):          # as in E2.train
    return torch.optim.AdamW([{"params": [p for p in params if p.dim() == 2], "lr": lr_theta},
                              {"params": [p for p in params if p.dim() == 1], "lr": lr_norm}], weight_decay=0.0)


# ----------------------------------------------------------------------------
# Offline theta-LR sweep on teacher traces
# ----------------------------------------------------------------------------

def n_response(rows):
    return sum(len(r["ids"]) - r["prompt_len"] for r in rows)


def sweep(cfg, deadline):
    teacher, student, tok, dev, eos = load_pair(cfg)
    prompts = json.load(open(data(cfg, "prompts.json")))[:cfg["sweep_pool"]]
    path = data(cfg, "traces.jsonl")
    rows = E.read_jsonl(path)
    rcfg = {**E2.CFG, **cfg["train"]}
    n, want = cfg["train"]["buffer"], cfg["sweep_tokens"] + cfg["heldout_tokens"]
    used = len(rows)
    while n_response(rows) < want and used < len(prompts):
        got = E2.rollout(teacher, tok, prompts[used:used + n], cfg["trace_max_new"], rcfg, cfg["seed"] + used, eos,
                         deadline)
        if got is None:
            return
        rows += [dict(ids=r["ids"].tolist(), prompt_len=r["prompt_len"]) for r in got]
        used += len(got)
        with open(path + ".tmp", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        os.replace(path + ".tmp", path)
        print(f"teacher traces: {n_response(rows)}/{want} tokens", flush=True)
    # hold out the last traces; train on the first ones
    cut, held = len(rows), 0
    while cut > 1 and held < cfg["heldout_tokens"]:
        cut -= 1
        held += n_response(rows[cut:cut + 1])
    as_t = [dict(ids=torch.tensor(r["ids"]), prompt_len=r["prompt_len"]) for r in rows]
    train_rows, held_rows = as_t[:cut], as_t[cut:]

    params = E2.trainable_parameters(student)
    init = E2.state_to_save(student)
    scaler = 2.0 ** 12 if next(teacher.parameters()).dtype == torch.float16 else 1.0
    per = max(1, cfg["train"]["buffer"] // cfg["train"]["updates"])
    res = read_json(E.path(cfg, "sweep.json"), {"loss": {}})
    for lr in cfg["sweep_lrs"]:
        if str(lr) in res["loss"]:
            continue
        E2.load_trained(student, init)
        opt = make_optimizer(params, lr, cfg["train"]["lr_norm"])
        E2.set_checkpointing(student, True)
        t0 = time.time()
        for i in range(0, len(train_rows), per):
            if deadline and time.time() > deadline:
                return
            E2.train_step(student, teacher, params, opt, train_rows[i:i + per], "dkl", scaler)
        E2.set_checkpointing(student, False)
        parts = [E2.sequence_loss(student, teacher, r["ids"], r["prompt_len"], "dkl", backward=False)
                 for r in held_rows]
        res["loss"][str(lr)] = sum(p[0] for p in parts) / max(1, sum(p[1] for p in parts))
        write_json(res, E.path(cfg, "sweep.json"))
        print(f"lr_theta {lr}: held-out loss {res['loss'][str(lr)]:.4f} ({time.time() - t0:.0f} s)", flush=True)
    finite = {k: v for k, v in res["loss"].items() if math.isfinite(v)}
    assert finite, f"every learning rate gave a non-finite loss: {res}"
    res.update(lr_theta=float(min(finite, key=finite.get)), train_tokens=n_response(rows[:cut]),
               heldout_tokens=held)
    write_json(res, E.path(cfg, "sweep.json"))


# ----------------------------------------------------------------------------
# On-policy training
# ----------------------------------------------------------------------------

def memory_probe(cfg, student, teacher):
    """One backward pass at the longest length, so an out-of-memory error shows now and not hours in."""
    n = cfg["probe_len"]
    if not n:
        return
    ids = torch.randint(0, teacher.config.vocab_size, (n,), generator=torch.Generator().manual_seed(0))
    E2.set_checkpointing(student, True)
    t0 = time.time()
    E2.sequence_loss(student, teacher, ids, 1, "dkl")
    E2.set_checkpointing(student, False)
    for p in student.parameters():
        p.grad = None
    peak = [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]
    print(f"memory probe: {n} tokens, {time.time() - t0:.1f} s, peak GiB per GPU {peak}", flush=True)


def train(cfg, deadline):
    teacher, student, tok, dev, eos = load_pair(cfg)
    prompts = json.load(open(data(cfg, "prompts.json")))[cfg["sweep_pool"]:]
    lr = read_json(E.path(cfg, "sweep.json"))["lr_theta"] if cfg["sweep_lrs"] else cfg["lr_theta"]
    E2.trainable_parameters(student)
    memory_probe(cfg, student, teacher)
    fp = read_json(E.path(cfg, "e2_manifest.json"))["fingerprint"]
    bad = [0]

    def record(hist):
        tokens = sum(h["tokens"] for h in hist)
        m = read_json(E.path(cfg, "e2_manifest.json"))
        marks = [("on_half.pt", cfg["train_tokens"] // 2)]
        if not m.get("extended"):
            marks.append(("on_34.pt", 3 * cfg["train_tokens"] // 4))       # half of an extended budget
        for name, at in marks:
            snap = E.path(cfg, name)
            if tokens >= at and not os.path.exists(snap):
                torch.save(dict(params=E2.state_to_save(student), tokens=tokens), snap + ".tmp")
                os.replace(snap + ".tmp", snap)
        write_json(dict(m, fingerprint=fp, tokens=tokens), E.path(cfg, "e2_manifest.json"))
        write_json(hist, E.path(cfg, "history.json"))

    def on_round(hist, _model):
        record(hist)
        bad[0] = 0 if hist[-1]["updates"] else bad[0] + 1
        if bad[0] >= 2:
            raise RuntimeError("two rounds in a row with every update non-finite")

    hist = E2.train(student, teacher, tok, prompts, E.path(cfg, "on.pt"),
             dict(cfg["train"], lr_theta=lr, seed=cfg["seed"], rounds=10 ** 6, hours=1e6,
                  target_tokens=cfg["train_tokens"]),
             eos_ids=eos, deadline=deadline, on_round=on_round, log=lambda x: print(x, flush=True))
    if hist:                    # a session killed between the checkpoint and the manifest catches up here
        record(hist)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def worker(cfg, name, deadline=None):
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    L.seed_all(cfg["seed"])
    model, tok, dev = load_student(cfg)
    E2.trainable_parameters(model)
    if name == "ON_half":
        ck = torch.load(E.path(cfg, "on_half.pt"), map_location="cpu")
        state, tokens = ck["params"], ck["tokens"]
    else:
        state, tokens = torch.load(E.path(cfg, "on.pt"), map_location="cpu")["params"], trained_tokens(cfg)
    if name == "ON_meantheta":                       # is it only a per-layer rescaling?
        state = {k: torch.full_like(v, float(v.mean())) if k.endswith(".theta") else v for k, v in state.items()}
    E2.load_trained(model, state)
    E2.set_weight_cache(model, True)
    check_finite(model, tok, dev, name)
    rows = json.load(open(data(cfg, "eval.json")))
    if name == "ON_half":
        rows = rows[:cfg["half_n"]]
    reqs = [dict(key=r["uid"], prompt=r["prompt"], max_new=r["max_new"]) for r in rows]
    golds = {r["uid"]: (r["gold"], "") for r in rows}
    t0 = time.time()
    recs = S.generate_into(cfg, model, tok, dev, reqs, E.path(cfg, f"{name}_generations.jsonl"), golds, deadline,
                           E.eos_ids(model, tok))
    if len(recs) < len(reqs):
        print(f"{name}: stopped at {len(recs)}/{len(reqs)} (time budget); not finalised")
        return
    write_json(dict(arm=name, fingerprint=cfg.get("fingerprint"), trained_tokens=tokens,
                    gen_seconds=time.time() - t0, gen_tokens=sum(r["n_tokens"] for r in recs),
                    math=L.summarize(recs), per_problem_math=L.per_problem_acc(recs),
                    protocol={k: cfg[k] for k in SHARED}), E.path(cfg, f"{name}.json"))


def s1_files(cfg) -> list:
    """(arm, result) for every attached S1 reference file (or copy under out_dir/s1) whose protocol
    matches this run in everything but the number of problems."""
    keys = ("model_id", "start_id", "onq_id", "math_max_tokens", "temperature", "top_p", "loop_stop", "seed")
    out = []
    for root in (cfg["input_dir"], E.path(cfg, "s1")):
        for arm in REFS:
            for f in sorted(glob.glob(os.path.join(root, "**", f"{arm}.json"), recursive=True)):
                r = read_json(f, {})
                p = r.get("protocol", {})
                if r.get("arm") == arm and all(p.get(k) == cfg[k] for k in keys):
                    out.append((arm, r))
    return out


def one_s1_run(found: list) -> dict:
    fps = {r.get("fingerprint") for _, r in found}
    if len(fps) > 1:
        raise SystemExit(f"S1 reference arms come from different code or settings (fingerprints {fps})")
    return dict(found)


def s1_results(cfg) -> dict:
    """The reference arms on cfg["math_n"] problems."""
    return one_s1_run([(a, r) for a, r in s1_files(cfg) if r["protocol"].get("math_n") == cfg["math_n"]])


def s1_gate(cfg) -> bool:
    """S1's validity gate (plan section 2), read on S1's own problems (the smallest set attached).
    Gap under 15 points: stop. 15-30: raises cfg["math_n"] to big_n and returns True."""
    by_n = {}
    for a, r in s1_files(cfg):
        by_n.setdefault(r["protocol"]["math_n"], []).append((a, r))
    full = [n for n, v in by_n.items() if {"A_start", "A_onq"} <= {a for a, _ in v}]
    if not full:
        print("WARNING: S1's A_start and A_onq are not attached: the validity gate was not checked", flush=True)
        return False
    s1 = one_s1_run(by_n[min(full)])
    start, onq = (s1[a]["per_problem_math"] for a in ("A_start", "A_onq"))
    keys = sorted(set(start) & set(onq))
    gap = sum(onq[k] - start[k] for k in keys) / len(keys)
    if gap < 0.15 - EPS:
        raise SystemExit(f"STOP: fix the harness (S1: OnQ - start = {gap:.3f} < 0.15)")
    if gap >= 0.30 - EPS:
        return False
    cfg["math_n"] = max(cfg["math_n"], cfg["big_n"])
    print(f"S1: OnQ - start = {gap:.3f}, between 0.15 and 0.30: final evals on {cfg['math_n']} problems", flush=True)
    return True


def ref_cfg(cfg) -> dict:
    """s1_run settings for A_start, A_onq and A_refit on this run's problems."""
    out = {**S.CFG, **{k: cfg[k] for k in SHARED}, "out_dir": E.path(cfg, "s1"),
           "delete_start_cache": cfg["delete_start_cache"], **cfg["s1_over"]}
    here = os.path.dirname(os.path.abspath(L.__file__))
    out["fingerprint"] = E.fingerprint(out, [os.path.join(here, f) for f in ("e1_lib.py", "e1_run.py", "s1_run.py")])
    os.makedirs(os.path.join(out["out_dir"], "data"), exist_ok=True)
    return out


def run_references(cfg, deadline) -> list:
    """S1 ran fewer problems than the final evals now use: run its reference arms on the larger set."""
    missing = [a for a in REFS if a not in s1_results(cfg)]
    if not missing:
        return []
    phase(cfg, "refs", deadline)
    rcfg = ref_cfg(cfg)
    failed = E.run_arms(rcfg, missing, script=S.__file__, deadline=deadline)
    pack = S.data(rcfg, "pack.pt")                        # large, and rebuilt when needed
    if os.path.exists(pack):
        os.remove(pack)
    if any(a not in s1_results(cfg) for a in REFS):
        print("reference arms not finished: start another session", flush=True)
    return failed


def analyse(cfg):
    res = {a: read_json(E.path(cfg, f"{a}.json")) for a in ARMS if E.done(cfg, a)}
    extended = read_json(E.path(cfg, "e2_manifest.json"), {}).get("extended", False)
    d = dict(trained_tokens=trained_tokens(cfg), math_n=cfg["math_n"], extended=extended,
             accuracy={a: r["math"]["accuracy"] for a, r in res.items()})
    s1 = s1_results(cfg)
    d["accuracy"].update({a: r["math"]["accuracy"] for a, r in s1.items()})
    if "ON" in res and "ON_half" in res:
        d["half_to_full"] = L.paired_bootstrap(res["ON_half"]["per_problem_math"], res["ON"]["per_problem_math"])
    if "ON" in res and "A_start" in s1 and "A_onq" in s1:
        on, base, top = (x["per_problem_math"] for x in (res["ON"], s1["A_start"], s1["A_onq"]))
        keys = sorted(set(on) & set(base) & set(top))
        mean = lambda x: sum(x[k] for k in keys) / len(keys)
        gap = mean(top) - mean(base)
        d["on_minus_start"] = L.paired_bootstrap(base, on)
        d["rho"] = (mean(on) - mean(base)) / gap if gap > 0 else None
        if "ON_meantheta" in res and mean(on) != mean(base):
            d["mean_theta_share_of_gain"] = (mean(res["ON_meantheta"]["per_problem_math"]) - mean(base)) / (
                mean(on) - mean(base))
        if "A_refit" in s1:
            d["on_minus_refit"] = L.paired_bootstrap(s1["A_refit"]["per_problem_math"], on)
        if d["rho"] is not None and "half_to_full" in d:
            if d["rho"] < 0.3 - EPS:
                if d["half_to_full"]["mean_diff"] < 0.05 - EPS:
                    d["verdict"] = "KILL scale-only"
                elif extended:
                    d["verdict"] = ("GRAY: rho < 0.3 and still rising after the one extension: no more method GPU; "
                                    "write the diagnostic")
                else:
                    d["verdict"] = "rho < 0.3 but still rising: one extension, train_tokens x 1.5"
            else:
                d["verdict"] = "not killed; GO and the equal-budget test need the FULL arm (not run here)"
    elif res:
        d["note"] = "S1 results (A_start, A_onq) not found: rho and the gates are not computed"
    print(json.dumps(d, indent=1))
    write_json(d, E.path(cfg, "decision.json"))
    return d


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------

def phase(cfg, name, deadline):
    """Run one phase in its own process, so its GPU memory is freed and a hang cannot outlive the budget."""
    params = data(cfg, "cfg.json")
    L.save_json(cfg, params)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--phase", name, "--params", params,
           "--deadline", str(deadline)]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run(cmd, check=True, env=env, timeout=max(60.0, deadline - time.time()) + 600)
    except subprocess.TimeoutExpired:
        print(f"{name}: killed after the time budget; the last checkpoint is kept", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="e1_params.json")
    ap.add_argument("--phase", choices=["prepare", "sweep", "train", "refs"])
    ap.add_argument("--worker")
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.params)
    if a.worker:
        return worker(cfg, a.worker, a.deadline)
    if a.phase:
        if a.phase == "refs":
            return S.prepare(ref_cfg(cfg))
        return prepare(cfg) if a.phase == "prepare" else {"sweep": sweep, "train": train}[a.phase](cfg, a.deadline)

    t0 = float(os.environ.get("E2_T0") or time.time())
    deadline = t0 + cfg["budget_hours"] * 3600 - cfg["margin_minutes"] * 60
    assert L.answers_match("\\frac{1}{2}", "0.5"), "answer checker is not working (math-verify)"
    bigger = s1_gate(cfg)                       # before the fingerprint: it may raise math_n
    fp = run_fingerprint(cfg)
    restore(cfg, fp)
    set_budget(cfg)
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env, fingerprint=fp), E.path(cfg, "run_config_e2.json"))
    print(env)

    need = [data(cfg, "eval.json"), data(cfg, "prompts.json"), cfg["pack_path"]]
    if not all(os.path.exists(p) for p in need):
        phase(cfg, "prepare", deadline)
    if cfg["sweep_lrs"] and "lr_theta" not in read_json(E.path(cfg, "sweep.json"), {}):
        phase(cfg, "sweep", deadline)
        if "lr_theta" not in read_json(E.path(cfg, "sweep.json"), {}):
            print("sweep not finished (time budget): start another session")
            return
    if trained_tokens(cfg) < cfg["train_tokens"] and time.time() < deadline:
        phase(cfg, "train", deadline)
    if trained_tokens(cfg) < cfg["train_tokens"]:
        print(f"training at {trained_tokens(cfg)}/{cfg['train_tokens']} tokens: start another session")
        return
    cfg["fingerprint"] = f"{fp}-{trained_tokens(cfg)}"      # more training means new evaluations
    failed = E.run_arms(cfg, list(ARMS), script=__file__, deadline=deadline)
    if bigger:
        failed += run_references(cfg, deadline)
    analyse(cfg)
    if failed:
        raise SystemExit(f"arms failed: {failed}")


if __name__ == "__main__":
    main()
