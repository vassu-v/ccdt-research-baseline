"""S2-swap: where does 2-bit recovery sit? A codes x scales x gains factorial. No training.

(Not the "S2" training screen of topic/reviews/method_redteam_and_e2_plan.md.)

  python s2_swap.py                   finish S1's missing arms and run S2's, one per GPU
  python s2_swap.py --worker ARM      (internal) build one variant, evaluate, save

A cell is (codes, scales, gains), each 0 = calibrated start, 1 = OnQ. Zero points follow the codes.
S1 covers four cells and one refit; they are read from its result files, never rerun once finished:

  000 A_start      111 A_onq      011 A_swap_scales      100 A_swap_codes      refit(start codes) A_refit

S1 ran the two swaps on the first swap_n problems only; the A_s2_top_* arms generate the other
problems for the same two variants. The closed-form refit (s1_run.refit_scales) replaces the scales
and does not depend on the gains or (beyond a tiny ridge) on the old scales, so the refitted hybrids
collapse to (codes, gains).

Changed after S1's partial results (engineering and arm completion, no threshold change): S1 arms that
have no result file (A_onq, A_swap_scales, A_swap_codes, A_refit) are finished here under S1's own
fingerprint, generating only the problems missing from their jsonl files; all generation uses
fastgen.generate_continuous (preallocated KV cache); the refit's linear solve runs on the CPU. S1's
files (e1_lib, e1_run, s1_run) are unchanged.

Decision rules: topic/EXPERIMENTS.md, "S2-swap" section.
"""
from __future__ import annotations

import argparse
import faulthandler
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

import torch

import e1_lib as L
import e1_run as E
import fastgen as F
import s1_run as S

ORIGINAL_GENERATE = L.generate_continuous

# name -> (kind, spec). Order is priority: a session that runs out of time loses the last ones.
SPECS = {
    "A_s2_refit_c1g0": ("refit", (1, 0)),
    "A_s2_top_swap_scales": ("top", "A_swap_scales"),     # cell 011
    "A_s2_top_swap_codes": ("top", "A_swap_codes"),       # cell 100
    "A_s2_c0s1g0": ("cell", (0, 1, 0)),
    "A_s2_c1s0g1": ("cell", (1, 0, 1)),
    "A_s2_c1s1g0": ("cell", (1, 1, 0)),
    "A_s2_c0s0g1": ("cell", (0, 0, 1)),
    "A_s2_refit_c1g1": ("refit", (1, 1)),
    "A_s2_refit_c0g1": ("refit", (0, 1)),                 # optional, not in the default list
}
DEFAULT_ARMS = [a for a in SPECS if a != "A_s2_refit_c0g1"]
CFG = {**S.CFG, "arms": DEFAULT_ARMS, "gate_gap": 0.15, "force": False, "budget_hours": 6.0, "expect_s0": None,
       "n_boot": 10000}
S1_NEEDED = ["A_start", "A_onq", "A_swap_scales", "A_swap_codes", "A_refit"]
S1_TODO = ["A_onq", "A_refit", "A_swap_codes", "A_swap_scales"]       # run order if unfinished
TOKENS_PER_PROBLEM = 4700                   # assumption for the time estimate; S1's long arms: 4100-4900
S1_CELLS = {(0, 0, 0): "A_start", (1, 1, 1): "A_onq", (0, 1, 1): "A_swap_scales", (1, 0, 0): "A_swap_codes"}
EPS = 1e-9                                  # gate boundaries must not depend on float rounding
PROTOCOL = ("model_id", "start_id", "onq_id", "math_n", "swap_n", "math_max_tokens", "temperature", "top_p",
            "loop_stop", "seed")


def load_cfg(params="e1_params.json") -> dict:
    over = json.load(open(params)) if os.path.exists(params) else {}
    over.pop("stage", None)
    cfg = {**CFG, **over}
    os.makedirs(os.path.join(cfg["out_dir"], "data"), exist_ok=True)
    return cfg


def read(cfg, name):
    with open(E.path(cfg, f"{name}.json")) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# S1's results: finished arms are checked and reused; unfinished ones are completed, never redone
# ----------------------------------------------------------------------------

def swap_arm(name: str) -> bool:
    return name.startswith("A_swap")


def load_s1(cfg) -> dict:
    """The finished S1 arms. A_start is required (gate, checkpoint check, S1's fingerprint)."""
    if not os.path.exists(E.path(cfg, "A_start.json")):
        raise SystemExit(f"S1 results missing in {cfg['out_dir']}: no A_start.json. Pull S1's outputs first.")
    res = {a: read(cfg, a) for a in S1_NEEDED if os.path.exists(E.path(cfg, f"{a}.json"))}
    fps = {r.get("fingerprint") for r in res.values()}
    if len(fps) != 1:
        raise SystemExit(f"S1 arms come from different code or settings (fingerprints {fps})")
    for a, r in res.items():
        bad = {k: (r["protocol"].get(k), cfg[k]) for k in PROTOCOL if r["protocol"].get(k) != cfg[k]}
        if bad:
            raise SystemExit(f"{a}: S1 protocol differs from this run (S1, here): {bad}")
    start = set(res["A_start"]["per_problem_math"])
    for a, r in res.items():
        got = set(r["per_problem_math"])
        if swap_arm(a):
            if len(got) != min(len(start), cfg["swap_n"]):
                raise SystemExit(f"{a}: unexpected number of problems")
        elif got != start:
            raise SystemExit(f"{a} and A_start cover different problems")
    return res


def s1_rows(cfg, name, fp) -> dict:
    """{problem: record} already generated for an S1 arm."""
    recs = E.read_jsonl(E.path(cfg, f"{name}_generations.jsonl"))
    mine = {r["unique_id"]: r for r in recs if r.get("fp") == fp}
    if recs and not mine:
        raise SystemExit(f"{name}: {len(recs)} saved traces, none under S1's fingerprint {fp}")
    return mine


def check_problems(cfg, s1):
    """The rebuilt eval set must be S1's, in S1's order (the swap arms ran the first swap_n)."""
    uids = [r["uid"] for r in json.load(open(S.data(cfg, "eval.json")))]
    if set(uids) != set(s1["A_start"]["per_problem_math"]):
        raise SystemExit("rebuilt eval set differs from S1's problems")
    fp = s1["A_start"]["fingerprint"]
    for a in S1_TODO:
        want = set(uids[:cfg["swap_n"]] if swap_arm(a) else uids)
        if a in s1:
            if set(s1[a]["per_problem_math"]) != want:
                raise SystemExit(f"{a}: S1 did not run the expected problems of the rebuilt set")
        elif not set(s1_rows(cfg, a, fp)) <= want:
            raise SystemExit(f"{a}: saved traces for problems outside the arm's set")


def gap_bounds(cfg, s1):
    """(lowest, highest) value OnQ - start can end at. Equal once A_onq is finished."""
    start = s1["A_start"]["math"]["accuracy"]
    if "A_onq" in s1:
        gap = s1["A_onq"]["math"]["accuracy"] - start
        return gap, gap
    n = len(s1["A_start"]["per_problem_math"])
    rows = s1_rows(cfg, "A_onq", s1["A_start"]["fingerprint"])
    right = sum(bool(r["correct"]) for r in rows.values())
    return right / n - start, (right + n - len(rows)) / n - start


def remaining(cfg, s1) -> dict:
    """{arm: problems still to generate} for this session."""
    n, out = len(s1["A_start"]["per_problem_math"]), {}
    for a in S1_TODO:
        if a not in s1:
            total = min(n, cfg["swap_n"]) if swap_arm(a) else n
            out[a] = total - len(s1_rows(cfg, a, s1["A_start"]["fingerprint"]))
    for a in cfg["arms"]:
        total = max(0, n - cfg["swap_n"]) if SPECS[a][0] == "top" else n
        if not E.done(cfg, a):
            have = {r["unique_id"] for r in E.read_jsonl(E.path(cfg, f"{a}_generations.jsonl"))
                    if r.get("fp") == cfg.get("fingerprint")}
            out[a] = max(0, total - len(have))
    return out


def gpu_hours(todo: dict, tok_per_s: float) -> float:
    """Single-GPU hours at a given speed per GPU, plus 0.05 h load per arm and 0.1 h per refit."""
    refits = sum("refit" in a for a in todo)
    return sum(todo.values()) * TOKENS_PER_PROBLEM / tok_per_s / 3600 + 0.05 * len(todo) + 0.1 * refits


# ----------------------------------------------------------------------------
# Engineering patches, applied around this module's own workers only
# ----------------------------------------------------------------------------

@contextlib.contextmanager
def patched(obj, name, value):
    real = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield real
    finally:
        setattr(obj, name, real)


def cpu_solve():
    """torch.linalg.solve on the CPU in float64: the T4 build has no kernel for it (S1's A_refit)."""
    real = torch.linalg.solve

    def solve(A, B):
        return real(A.cpu().double(), B.cpu().double()).to(A.device, A.dtype)

    return patched(torch.linalg, "solve", solve)


def fast_generate():
    """Use fastgen, after a short greedy comparison with the original on the device in use."""
    checked = []

    def generate(model, tok, requests, *args, **kwargs):
        if not checked:
            probe = [dict(r, max_new=min(32, r["max_new"])) for r in requests[:4]]
            got = []
            for fn in (ORIGINAL_GENERATE, F.generate_continuous):
                out = {}
                fn(model, tok, probe, 0.0, 1.0, len(probe), 0, lambda o: out.__setitem__(o["key"], o["token_ids"]),
                   eos_ids=kwargs.get("eos_ids"), loop_stop=False)
                got.append(out)
            same = sum(got[0][r["key"]] == got[1][r["key"]] for r in probe)
            print(f"fastgen check: {same}/{len(probe)} greedy probes identical to e1_lib", flush=True)
            if same < max(1, len(probe) - 1):              # one fp16 tie may flip on a GPU
                raise RuntimeError("fastgen disagrees with e1_lib.generate_continuous")
            checked.append(True)
        return F.generate_continuous(model, tok, requests, *args, **kwargs)

    return patched(L, "generate_continuous", generate)


# ----------------------------------------------------------------------------
# Variants
# ----------------------------------------------------------------------------

def hybrid(pack, codes: int, scales: int) -> dict:
    src = (pack["start"], pack["onq"])
    return {n: (src[codes][n][0], src[scales][n][1], src[codes][n][2]) for n in pack["start"]}


def build(cfg, name, model, dev):
    """Turn the FP model into the named variant in place."""
    kind, spec = SPECS[name]
    if kind == "top":                                       # exactly S1's construction
        return S.build(cfg, spec, model, dev)
    pack = torch.load(S.data(cfg, "pack.pt"))
    g = cfg["group_size"]
    if kind == "cell":
        codes, scales, gains = spec
        quant = hybrid(pack, codes, scales)
    else:
        codes, gains = spec
        calib = torch.load(S.data(cfg, "calib.pt"))[:cfg["refit_n"]]
        # same prior (start scales) and same rule as S1's A_refit; needs the FP weights, so before loading
        quant = S.refit_scales(model, hybrid(pack, codes, 0), calib, dev, g, cfg["refit_damp"])
    rest = pack["onq_rest" if gains else "rest"]
    S.set_weights(model, quant, rest, g)
    differ = [k for k in pack["onq_rest"] if not torch.equal(pack["onq_rest"][k].float(), pack["rest"][k].float())]
    return dict(kind=kind, spec=list(spec), gain_tensors_differing=len(differ),
                differing_not_norm=[k for k in differ if "norm" not in k])


@torch.no_grad()
def check_start(cfg, model, s1):
    """The start checkpoint must still be the one S1 evaluated (same weight error against FP)."""
    want = s1["A_start"]["build"]["rel_weight_error_vs_fp"]
    start = torch.load(S.data(cfg, "pack.pt"))["start"]
    params = dict(model.named_parameters())
    num = den = 0.0
    for n, (c, s, z) in start.items():
        W = params[n + ".weight"].detach().float().cpu()
        num += float(((S.dequant(c, s, z, cfg["group_size"]) - W) ** 2).sum())
        den += float((W ** 2).sum())
    if abs(num / den - want) > 1e-4 * want:
        raise RuntimeError(f"start checkpoint changed since S1: weight error {num / den} vs {want}")


def finish_s1(cfg, name, deadline=None):
    """Run S1's own worker for an unfinished arm, under S1's fingerprint: only missing traces are made."""
    cfg = {**cfg, "fingerprint": cfg["s1_fingerprint"]}
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    start = read(cfg, "A_start")
    restored = len(s1_rows(cfg, name, cfg["fingerprint"]))
    real_build = S.build

    def build(c, arm, model, dev):
        check_start(c, model, {"A_start": start})               # before the weights are replaced
        with cpu_solve():
            return real_build(c, arm, model, dev)

    with patched(S, "build", build), fast_generate():
        S.worker(cfg, name, deadline)
    if E.done(cfg, name):
        L.save_json(dict(read(cfg, name), completed_by=dict(script="s2_swap.py", generator="fastgen",
                                                           traces_restored=restored)),
                    E.path(cfg, f"{name}.json"))


def worker(cfg, name, deadline=None):
    if name in S1_NEEDED:
        return finish_s1(cfg, name, deadline)
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    s1 = load_s1(cfg)
    L.seed_all(cfg["seed"])
    model, tok, dev = E.load_model(cfg)
    check_start(cfg, model, s1)                             # before the weights are replaced
    with cpu_solve():
        info = build(cfg, name, model, dev)
    with torch.no_grad():
        probe = torch.tensor([tok("Compute 17 * 23. " * 20).input_ids], device=dev)
        if not torch.isfinite(model(probe, use_cache=False).logits).all():
            raise RuntimeError(f"{name}: non-finite logits (fp16 overflow?)")
    rows = json.load(open(S.data(cfg, "eval.json")))
    if SPECS[name][0] == "top":
        rows = rows[cfg["swap_n"]:]
    eos = E.eos_ids(model, tok)
    reqs = [dict(key=r["uid"], prompt=r["prompt"], max_new=r["max_new"]) for r in rows]
    golds = {r["uid"]: (r["gold"], "") for r in rows}
    t0 = time.time()
    with fast_generate():
        recs = S.generate_into(cfg, model, tok, dev, reqs, E.path(cfg, f"{name}_generations.jsonl"), golds, deadline,
                               eos)
    if len(recs) < len(reqs):
        print(f"{name}: stopped at {len(recs)}/{len(reqs)} (time budget); not finalised")
        return
    L.save_json(dict(arm=name, fingerprint=cfg.get("fingerprint"), build=info, gen_seconds=time.time() - t0,
                     gen_tokens=sum(r["n_tokens"] for r in recs), math=L.summarize(recs),
                     per_problem_math=L.per_problem_acc(recs), protocol={k: cfg[k] for k in PROTOCOL}),
                E.path(cfg, f"{name}.json"))


# ----------------------------------------------------------------------------
# Analysis and pre-registered rules
# ----------------------------------------------------------------------------

def merge(parts: list) -> dict:
    """One cell from one or two result files over disjoint problems."""
    n = sum(p["math"]["n"] for p in parts)
    out = {"per_problem": {k: v for p in parts for k, v in p["per_problem_math"].items()}}
    for k in ("accuracy", "terminated", "loop_rate", "mean_tokens"):
        out[k] = sum(p["math"][k] * p["math"]["n"] for p in parts) / n
    out["n"] = len(out["per_problem"])
    return out


def boot(num: torch.Tensor, den: torch.Tensor = None, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of a per-problem contrast (or sum(num)/sum(den)) with a percentile 95% CI over problems."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(num), (n_boot, len(num)), generator=gen)
    if den is None:
        point, draws = float(num.mean()), num[idx].mean(1)
    else:
        if float(den.sum()) <= 0:
            return {"value": None, "ci95": None}
        d = den[idx].sum(1)
        point, draws = float(num.sum() / den.sum()), num[idx].sum(1)[d > 0] / d[d > 0]
    q = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=draws.dtype))
    return {"value": point, "ci95": [float(q[0]), float(q[1])]}


def vec(per_problem: dict, keys: list) -> torch.Tensor:
    return torch.tensor([per_problem[k] for k in keys], dtype=torch.float64)


def shapley(x: dict, factor: int) -> torch.Tensor:
    """Per-problem Shapley value of one of the three factors; the three sum to x[111] - x[000]."""
    others = [i for i in range(3) if i != factor]
    total = 0
    for a in (0, 1):
        for b in (0, 1):
            lo = [0, 0, 0]
            lo[others[0]], lo[others[1]] = a, b
            hi = list(lo)
            hi[factor] = 1
            total = total + (x[tuple(hi)] - x[tuple(lo)]) * (1 / 3 if a == b else 1 / 6)
    return total


def factorial_rules(cells: dict, n_boot: int) -> dict:
    """cells: {(c, s, g): per-problem dict}. All eight are needed."""
    keys = sorted(set.intersection(*(set(v) for v in cells.values())))
    x = {c: vec(v, keys) for c, v in cells.items()}
    gap = x[1, 1, 1] - x[0, 0, 0]
    d = {"n": len(keys), "gap": boot(gap, n_boot=n_boot)}
    for i, name in enumerate(("codes", "scales", "gains")):
        phi = shapley(x, i)
        d[name] = dict(points=boot(phi, n_boot=n_boot), share=boot(phi, gap, n_boot=n_boot))
    inter = sum(x[1, 1, g] - x[1, 0, g] - x[0, 1, g] + x[0, 0, g] for g in (0, 1)) / 2
    d["codes_x_scales"] = boot(inter, gap, n_boot=n_boot)

    g = d["gains"]["points"]
    lo, hi = g["ci95"]
    d["gains_verdict"] = ("matter" if abs(g["value"]) >= 0.05 - EPS and (lo > EPS or hi < -EPS) else
                          "negligible" if lo >= -0.05 - EPS and hi <= 0.05 + EPS else "undetermined")
    if d["gap"]["value"] < 0.15 - EPS or d["gap"]["ci95"][0] <= EPS:
        d["location"] = "no attribution: gap too small on these problems"
        return d
    i = d["codes_x_scales"]
    codes, scales = d["codes"]["share"], d["scales"]["share"]
    if abs(i["value"]) >= 0.5 - EPS and (i["ci95"][0] > EPS or i["ci95"][1] < -EPS):
        d["location"] = "co-adapted" if i["value"] > 0 else "redundant"
    elif codes["value"] >= 2 / 3 - EPS and codes["ci95"][0] >= 0.5 - EPS:
        d["location"] = "codes"
    elif scales["value"] >= 2 / 3 - EPS and scales["ci95"][0] >= 0.5 - EPS:
        d["location"] = "scales"
    elif codes["ci95"][0] > EPS and scales["ci95"][0] > EPS:
        d["location"] = "split"
    else:
        d["location"] = "inconclusive"
    return d


def refit_rules(start, onq, raw_codes, refit_c0, refit_c1, n_boot: int) -> dict:
    """Arguments are per-problem dicts; refit_c0 is S1's A_refit, refit_c1 the same rule on OnQ's codes."""
    keys = sorted(set(start) & set(onq) & set(raw_codes) & set(refit_c0) & set(refit_c1))
    a, b, raw, r0, r1 = (vec(v, keys) for v in (start, onq, raw_codes, refit_c0, refit_c1))
    share = boot(r1 - r0, b - a, n_boot=n_boot)
    mismatch = boot(r1 - raw, n_boot=n_boot)
    if share["value"] is None:
        verdict = "no attribution"
    elif share["value"] >= 0.5 - EPS and share["ci95"][0] > EPS:
        verdict = "OnQ codes help under a generic scale fit"
    elif share["ci95"][1] < 1 / 3 - EPS:
        verdict = "OnQ codes do not suffice under a generic scale fit"
    else:
        verdict = "inconclusive"
    return dict(n=len(keys), code_effect_share=share, refit_minus_raw_codes_swap=mismatch, verdict=verdict,
                raw_codes_swap_was_scale_mismatch=mismatch["value"] >= 0.10 - EPS and mismatch["ci95"][0] > EPS)


def claim(location: str, refit_verdict: str) -> str:
    if location == "codes":
        return ("codes carry the recovery" if "do not suffice" not in refit_verdict
                else "swaps say codes, refit disagrees: report both, no location claim")
    if location == "scales":
        return ("scales carry the recovery" if "codes help" not in refit_verdict
                else "swaps say scales, refit disagrees: report both, no location claim")
    return f"no single location ({location})"


def gate_met(gap: float, gate: float) -> bool:
    return gap >= gate - EPS


def analyse(cfg):
    s1 = load_s1(cfg)
    new = {a: read(cfg, a) for a in SPECS if E.done(cfg, a)}
    missing = [a for a in S1_NEEDED if a not in s1]
    if missing:
        d = dict(incomplete_s1=missing, finished_s2=sorted(new))
        print(json.dumps(d, indent=1))
        L.save_json(d, E.path(cfg, "decision_s2.json"))
        return d
    cells = {c: merge([s1[a]]) for c, a in S1_CELLS.items()}
    for a, r in new.items():
        kind, spec = SPECS[a]
        if kind == "cell":
            cells[spec] = merge([r])
        elif kind == "top":
            c = next(c for c, v in S1_CELLS.items() if v == spec)
            cells[c] = merge([s1[spec], r])
    refits = {(0, 0): merge([s1["A_refit"]])}
    refits.update({SPECS[a][1]: merge([r]) for a, r in new.items() if SPECS[a][0] == "refit"})

    def row(v):
        return {k: v[k] for k in ("n", "accuracy", "terminated", "loop_rate", "mean_tokens")}

    d = dict(cells={"c%ds%dg%d" % k: row(v) for k, v in sorted(cells.items())},
             refits={"c%dg%d" % k: row(v) for k, v in sorted(refits.items())})
    full = cells[0, 0, 0]["n"]                     # A_start: every evaluated problem
    short = {"c%ds%dg%d" % k: v["n"] for k, v in cells.items() if v["n"] < full}
    if len(cells) == 8 and not short:
        d["factorial"] = factorial_rules({k: v["per_problem"] for k, v in cells.items()}, cfg["n_boot"])
    else:
        d["factorial"] = dict(missing=["c%ds%dg%d" % (c, s, g) for c in (0, 1) for s in (0, 1) for g in (0, 1)
                                       if (c, s, g) not in cells], short_of_problems=short)
    if (1, 0) in refits:
        d["refit"] = refit_rules(*(cells[c]["per_problem"] for c in ((0, 0, 0), (1, 1, 1), (1, 0, 0))),
                                 refits[0, 0]["per_problem"], refits[1, 0]["per_problem"], cfg["n_boot"])
        if "location" in d["factorial"]:
            d["claim"] = claim(d["factorial"]["location"], d["refit"]["verdict"])
    print(json.dumps(d, indent=1))
    L.save_json(d, E.path(cfg, "decision_s2.json"))
    return d


def prepare_with_retry(cmd, deadline: float, limit: float = 900.0, tries: int = 3):
    """Run the setup step with a time limit: a dataset stream can hang for hours after a network error."""
    for i in range(tries):
        try:
            return subprocess.run(cmd, check=True, timeout=max(1.0, min(limit, deadline - time.time())))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(f"setup attempt {i + 1}/{tries} failed: {type(e).__name__}", flush=True)
            if i == tries - 1 or time.time() >= deadline:
                raise


def watchdog(deadline: float, grace: float = 900.0):
    """Kill worker processes still alive `grace` seconds past the deadline, so a hung arm cannot hold the GPU.
    Returns an Event that is set once it has fired."""
    fired = threading.Event()

    def fire():
        fired.set()
        print("watchdog: past the deadline, killing workers", flush=True)
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/stat") as f:
                    if int(f.read().rsplit(")", 1)[1].split()[1]) == os.getpid():
                        os.kill(int(pid), signal.SIGKILL)
            except (OSError, ValueError):
                pass

    t = threading.Timer(max(1.0, deadline + grace - time.time()), fire)
    t.daemon = True
    t.start()
    return fired


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="e1_params.json")
    ap.add_argument("--worker")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.params)
    if a.worker:
        if a.deadline:                              # a stuck worker writes its stacks to the arm's log
            faulthandler.dump_traceback_later(max(1.0, a.deadline + 600 - time.time()))
        try:
            return worker(cfg, a.worker, a.deadline)
        finally:
            faulthandler.cancel_dump_traceback_later()
    if a.prepare:
        return S.prepare(cfg)
    deadline = time.time() + cfg["budget_hours"] * 3600
    killed = watchdog(deadline)
    assert L.answers_match("\\frac{1}{2}", "0.5"), "answer checker is not working (math-verify)"
    s1 = load_s1(cfg)                                       # fails here, before any download
    cfg["s1_fingerprint"] = s1["A_start"]["fingerprint"]
    lo, hi = gap_bounds(cfg, s1)
    print(f"S1: OnQ - start = {lo:.3f}" if "A_onq" in s1 else
          f"S1: OnQ - start ends between {lo:.3f} and {hi:.3f} (A_onq unfinished)")
    if not gate_met(hi, cfg["gate_gap"]) and not cfg["force"]:
        L.save_json(dict(run=False, gap=hi, gate=cfg["gate_gap"]), E.path(cfg, "decision_s2.json"))
        print("gate not met: nothing to attribute, no arm run")
        return
    here = os.path.dirname(os.path.abspath(L.__file__))
    cfg["fingerprint"] = E.fingerprint(cfg, [L.__file__, E.__file__, S.__file__, F.__file__,
                                             os.path.join(here, "s2_swap.py")])
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env), E.path(cfg, "run_config_s2.json"))
    print(env)
    if not all(os.path.exists(S.data(cfg, n)) for n in ("pack.pt", "eval.json", "calib.pt")):
        L.save_json(cfg, S.data(cfg, "cfg.json"))
        prepare_with_retry([sys.executable, os.path.abspath(__file__), "--prepare", "--params",
                            S.data(cfg, "cfg.json")], deadline)
    check_problems(cfg, s1)
    if cfg["expect_s0"]:                                    # the OnQ checkpoint must match what S0 read
        got = json.load(open(E.path(cfg, "s0_report.json")))
        for k, v in cfg["expect_s0"].items():
            if abs(got[k] - v) > 1e-3 * abs(v):
                raise SystemExit(f"S0 {k} = {got[k]}, expected {v}: a public checkpoint changed")
    todo = remaining(cfg, s1)
    print("to generate (problems):", todo, "| total", sum(todo.values()))
    print("projected single-GPU hours: " + ", ".join(f"{gpu_hours(todo, v):.1f} at {v} tok/s" for v in (40, 100, 200)))
    first = [a for a in S1_TODO if a not in s1]
    failed = []
    if not gate_met(lo, cfg["gate_gap"]) and not cfg["force"]:      # not decided yet: S1's arms first
        failed = E.run_arms(cfg, first, script=__file__, deadline=deadline) if first else []
        s1 = load_s1(cfg)
        lo, hi = gap_bounds(cfg, s1)
        if not gate_met(lo, cfg["gate_gap"]):
            L.save_json(dict(run=False, gap_bounds=[lo, hi], gate=cfg["gate_gap"]), E.path(cfg, "decision_s2.json"))
            print("gate not met: no S2 arm run")
            return
        first = []
    failed += E.run_arms(cfg, first + list(cfg["arms"]), script=__file__, deadline=deadline)
    done_s1 = load_s1(cfg)
    if all(a in done_s1 for a in S1_NEEDED):
        S.analyse({**cfg, "fingerprint": cfg["s1_fingerprint"]})    # S1's gates on its now complete arms
    analyse(cfg)
    if failed and not killed.is_set():              # after a watchdog kill, end cleanly so outputs are kept
        raise SystemExit(f"arms failed: {failed}")

if __name__ == "__main__":
    main()
