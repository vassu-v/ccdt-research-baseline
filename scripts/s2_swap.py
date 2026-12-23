"""S2-swap: where does 2-bit recovery sit? A codes x scales x gains factorial. No training.

(Not the "S2" training screen of topic/reviews/method_redteam_and_e2_plan.md.)

  python s2_swap.py                   check S1's results, then run the missing arms, one per GPU
  python s2_swap.py --worker ARM      (internal) build one variant, evaluate, save

A cell is (codes, scales, gains), each 0 = calibrated start, 1 = OnQ. Zero points follow the codes.
S1 already has four cells and one refit; they are read from its result files, never rerun:

  000 A_start      111 A_onq      011 A_swap_scales      100 A_swap_codes      refit(start codes) A_refit

S1 ran the two swaps on the first swap_n problems only; the A_s2_top_* arms generate the other
problems for the same two variants. The closed-form refit (s1_run.refit_scales) replaces the scales
and does not depend on the gains or (beyond a tiny ridge) on the old scales, so the refitted hybrids
collapse to (codes, gains).

Decision rules: topic/EXPERIMENTS.md, "S2-swap" section.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch

import e1_lib as L
import e1_run as E
import s1_run as S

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
# S1's results: required, checked, never recomputed
# ----------------------------------------------------------------------------

def load_s1(cfg) -> dict:
    missing = [a for a in S1_NEEDED if not os.path.exists(E.path(cfg, f"{a}.json"))]
    if missing:
        raise SystemExit(f"S1 results missing in {cfg['out_dir']}: {missing}. Finish S1 first (not rerun here).")
    res = {a: read(cfg, a) for a in S1_NEEDED}
    fps = {r.get("fingerprint") for r in res.values()}
    if len(fps) != 1:
        raise SystemExit(f"S1 arms come from different code or settings (fingerprints {fps})")
    for a, r in res.items():
        bad = {k: (r["protocol"].get(k), cfg[k]) for k in PROTOCOL if r["protocol"].get(k) != cfg[k]}
        if bad:
            raise SystemExit(f"{a}: S1 protocol differs from this run (S1, here): {bad}")
    n = len(res["A_start"]["per_problem_math"])
    for a in ("A_onq", "A_refit"):
        if set(res[a]["per_problem_math"]) != set(res["A_start"]["per_problem_math"]):
            raise SystemExit(f"{a} and A_start cover different problems")
    for a in ("A_swap_scales", "A_swap_codes"):
        if len(res[a]["per_problem_math"]) != min(n, cfg["swap_n"]):
            raise SystemExit(f"{a}: unexpected number of problems")
    return res


def check_problems(cfg, s1):
    """The rebuilt eval set must be S1's, in S1's order (the swap arms ran the first swap_n)."""
    uids = [r["uid"] for r in json.load(open(S.data(cfg, "eval.json")))]
    if set(uids) != set(s1["A_start"]["per_problem_math"]):
        raise SystemExit("rebuilt eval set differs from S1's problems")
    for a in ("A_swap_scales", "A_swap_codes"):
        if set(uids[:cfg["swap_n"]]) != set(s1[a]["per_problem_math"]):
            raise SystemExit(f"{a}: S1 did not run the first {cfg['swap_n']} problems of the rebuilt set")


def projected_hours(cfg, s1) -> float:
    """T4-hours from S1's own generation speed, plus about 0.1 h per refit and 0.05 h load per arm."""
    per = sum(r["gen_seconds"] for r in s1.values()) / sum(r["math"]["n"] for r in s1.values()) / 3600
    n, total = cfg["math_n"], 0.0
    for a in cfg["arms"]:
        kind = SPECS[a][0]
        total += per * (max(0, n - cfg["swap_n"]) if kind == "top" else n) + 0.05 + 0.1 * (kind == "refit")
    return total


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


def worker(cfg, name, deadline=None):
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    s1 = load_s1(cfg)
    L.seed_all(cfg["seed"])
    model, tok, dev = E.load_model(cfg)
    check_start(cfg, model, s1)                             # before the weights are replaced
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
    recs = S.generate_into(cfg, model, tok, dev, reqs, E.path(cfg, f"{name}_generations.jsonl"), golds, deadline, eos)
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="e1_params.json")
    ap.add_argument("--worker")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.params)
    if a.worker:
        return worker(cfg, a.worker, a.deadline)
    if a.prepare:
        return S.prepare(cfg)
    deadline = time.time() + cfg["budget_hours"] * 3600
    assert L.answers_match("\\frac{1}{2}", "0.5"), "answer checker is not working (math-verify)"
    s1 = load_s1(cfg)                                       # fails here, before any download
    gap = s1["A_onq"]["math"]["accuracy"] - s1["A_start"]["math"]["accuracy"]
    print(f"S1: OnQ - start = {gap:.3f} | projected {projected_hours(cfg, s1):.1f} T4-h for {len(cfg['arms'])} arms")
    if not gate_met(gap, cfg["gate_gap"]) and not cfg["force"]:
        L.save_json(dict(run=False, gap=gap, gate=cfg["gate_gap"]), E.path(cfg, "decision_s2.json"))
        print("gate not met: nothing to attribute, no arm run")
        return
    here = os.path.dirname(os.path.abspath(L.__file__))
    cfg["fingerprint"] = E.fingerprint(cfg, [L.__file__, E.__file__, S.__file__, os.path.join(here, "s2_swap.py")])
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env), E.path(cfg, "run_config_s2.json"))
    print(env)
    if not all(os.path.exists(S.data(cfg, n)) for n in ("pack.pt", "eval.json", "calib.pt")):
        L.save_json(cfg, S.data(cfg, "cfg.json"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--prepare", "--params", S.data(cfg, "cfg.json")],
                       check=True)
    check_problems(cfg, s1)
    if cfg["expect_s0"]:                                    # the OnQ checkpoint must match what S0 read
        got = json.load(open(E.path(cfg, "s0_report.json")))
        for k, v in cfg["expect_s0"].items():
            if abs(got[k] - v) > 1e-3 * abs(v):
                raise SystemExit(f"S0 {k} = {got[k]}, expected {v}: a public checkpoint changed")
    failed = E.run_arms(cfg, list(cfg["arms"]), script=__file__, deadline=deadline)
    analyse(cfg)
    if failed:
        raise SystemExit(f"arms failed: {failed}")


if __name__ == "__main__":
    main()
