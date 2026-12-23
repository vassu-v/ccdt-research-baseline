"""CPU tests for S2-swap: hybrids, the decision rules, and S1 -> S2 end to end with a tiny model."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import s1_run as S  # noqa: E402
import s2_swap as T  # noqa: E402
from test_s1_cpu import G, make_checkpoints  # noqa: E402

KEYS = [f"p{i}" for i in range(200)]
CUBE = [(c, s, g) for c in (0, 1) for s in (0, 1) for g in (0, 1)]


def cube(right):
    """right(c, s, g, i) -> is problem i solved in that cell."""
    return {k: {p: float(right(*k, i)) for i, p in enumerate(KEYS)} for k in CUBE}


def test_factorial_rules():
    base = lambda i: i < 40                                   # 20% at the start
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (c and i < 140)), 2000)
    assert d["location"] == "codes" and abs(d["codes"]["share"]["value"] - 1) < 1e-9, d
    assert d["gains_verdict"] == "negligible" and abs(d["scales"]["share"]["value"]) < 1e-9, d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (s and i < 140)), 2000)
    assert d["location"] == "scales", d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (c and s and i < 140)), 2000)
    assert d["location"] == "co-adapted" and abs(d["codes_x_scales"]["value"] - 1) < 1e-9, d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or ((c or s) and i < 140)), 2000)
    assert d["location"] == "redundant", d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (c and i < 90) or (s and 90 <= i < 140)), 2000)
    assert d["location"] == "split", d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (g and i < 140)), 2000)
    assert d["gains_verdict"] == "matter" and d["location"] == "inconclusive", d
    d = T.factorial_rules(cube(lambda c, s, g, i: base(i) or (c and i < 50)), 2000)
    assert d["location"].startswith("no attribution"), d


def test_boundaries_and_checker():
    """Findings 5 and 6: exactly 15 points runs; a broken answer checker stops the run."""
    assert 0.60 - 0.45 < 0.15 and T.gate_met(0.60 - 0.45, 0.15) and not T.gate_met(0.145, 0.15)
    real = T.L.answers_match
    T.L.answers_match = lambda *_: False
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            T.main([])
        except AssertionError as e:
            assert "math-verify" in str(e), e
        else:
            raise AssertionError("ran with a broken checker")
        finally:
            T.L.answers_match = real
            os.chdir(cwd)


def test_shapley_sums_to_gap():
    gen = torch.Generator().manual_seed(0)
    x = {k: torch.rand(50, generator=gen).double() for k in CUBE}
    total = sum(T.shapley(x, i) for i in range(3))
    assert torch.allclose(total, x[1, 1, 1] - x[0, 0, 0])


def test_refit_rules_and_claim():
    acc = lambda n: {p: float(i < n) for i, p in enumerate(KEYS)}
    d = T.refit_rules(acc(40), acc(140), acc(50), acc(60), acc(130), 2000)
    assert d["verdict"].endswith("help under a generic scale fit") and d["raw_codes_swap_was_scale_mismatch"], d
    d = T.refit_rules(acc(40), acc(140), acc(60), acc(60), acc(62), 2000)
    assert "do not suffice" in d["verdict"] and not d["raw_codes_swap_was_scale_mismatch"], d
    assert T.claim("codes", "OnQ codes help under a generic scale fit") == "codes carry the recovery"
    assert "disagrees" in T.claim("codes", d["verdict"])
    assert "disagrees" in T.claim("scales", "OnQ codes help under a generic scale fit")
    assert T.claim("split", "inconclusive").startswith("no single location")


def test_cpu_solve_and_bounds(tmp):
    gen = torch.Generator().manual_seed(0)
    A = torch.rand(5, 4, 4, generator=gen).double() + 4 * torch.eye(4)
    b = torch.rand(5, 4, 1, generator=gen).double()
    real = torch.linalg.solve
    with T.cpu_solve():
        assert torch.linalg.solve is not real and torch.equal(torch.linalg.solve(A, b), real(A, b))
    assert torch.linalg.solve is real
    cfg = {**T.CFG, "out_dir": tmp}
    probs = {f"p{i}": 0.0 for i in range(10)}
    s1 = {"A_start": dict(fingerprint="f", math=dict(accuracy=0.1), per_problem_math=probs)}
    with open(os.path.join(tmp, "A_onq_generations.jsonl"), "w") as f:
        for i in range(6):
            f.write(json.dumps(dict(fp="f", unique_id=f"p{i}", correct=i < 4)) + "\n")
    lo, hi = T.gap_bounds(cfg, s1)
    assert abs(lo - 0.3) < 1e-9 and abs(hi - 0.7) < 1e-9, (lo, hi)
    todo = T.remaining({**cfg, "arms": [], "swap_n": 4}, s1)
    assert todo == {"A_onq": 4, "A_refit": 10, "A_swap_codes": 4, "A_swap_scales": 4}, todo


def cut_s1(out):
    """S1 as pulled from Kaggle: two arms partial (text stripped), two never run."""
    full = {}
    for a in T.S1_TODO:
        path = os.path.join(out, a + "_generations.jsonl")
        full[a] = {r["unique_id"]: r for r in T.E.read_jsonl(path)}
        os.remove(os.path.join(out, a + ".json"))
        os.remove(path)
    kept = {}
    for a, k in (("A_onq", 3), ("A_swap_scales", 1)):
        kept[a] = [{x: v for x, v in r.items() if x != "text"} for r in list(full[a].values())[:k]]
        with open(os.path.join(out, a + "_generations.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in kept[a])
    return full, kept


def test_finish_s1(tmp, model_dir, start_dir, onq_dir):
    """S2 completes S1: only missing problems, S1's fingerprint, refit included; decisions then exist."""
    cfg = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, test=True, group_size=G, math_n=6, swap_n=4,
               math_max_tokens=40, forced_max_tokens=8, batch_size=4, calib_n=4, calib_seqlen=64, refit_n=4,
               out_dir="e1_results", stage="s2-swap", n_boot=200, force=True)
    out = os.path.join(tmp, "e1_results")
    p = run("run_s1_with_fakes.py", tmp, {**cfg, "stage": "s1"})
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    fp = json.load(open(os.path.join(out, "A_start.json")))["fingerprint"]
    n = len(json.load(open(os.path.join(out, "data", "eval.json"))))
    full, kept = cut_s1(out)
    os.remove(os.path.join(out, "data", "pack.pt"))
    p = run("run_s2_with_fakes.py", tmp, cfg)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    for a in T.S1_TODO:
        r = json.load(open(os.path.join(out, a + ".json")))
        rows = T.E.read_jsonl(os.path.join(out, a + "_generations.jsonl"))
        assert r["fingerprint"] == fp and r["math"]["n"] == len(rows) == len(full[a]), (a, r["math"]["n"], len(rows))
        assert rows[:len(kept.get(a, []))] == kept.get(a, []), (a, "restored traces changed")
        assert r["completed_by"]["traces_restored"] == len(kept.get(a, [])), r["completed_by"]
    for a in ("A_refit", "A_swap_codes"):                  # from scratch: same traces as S1's own run
        new = {r["unique_id"]: r for r in T.E.read_jsonl(os.path.join(out, a + "_generations.jsonl"))}
        assert new == full[a], a
    log = open(os.path.join(out, "logs", "A_refit.log")).read()
    assert "fastgen check: " in log, log[-2000:]
    d = json.load(open(os.path.join(out, "decision_s2.json")))
    assert len(d["cells"]) == 8 and all(v["n"] == n for v in d["cells"].values()) and "claim" in d, d
    assert json.load(open(os.path.join(out, "decision.json")))["accuracy"].keys() >= set(T.S1_NEEDED)


def test_hybrids_match_s1(tmp, model_dir, start_dir, onq_dir):
    """Cells 111, 011 and 100 built here are exactly S1's A_onq, A_swap_scales and A_swap_codes."""
    from transformers import AutoModelForCausalLM
    cfg = {**T.CFG, "start_id": start_dir, "onq_id": onq_dir, "group_size": G, "out_dir": os.path.join(tmp, "h")}
    os.makedirs(os.path.join(cfg["out_dir"], "data"))
    S.s0(cfg)
    load = lambda: AutoModelForCausalLM.from_pretrained(model_dir, attn_implementation="sdpa").eval()
    weights = lambda m: torch.cat([p.detach().flatten().float() for p in m.parameters()])
    pack = torch.load(S.data(cfg, "pack.pt"))
    for (c, s, g), arm in T.S1_CELLS.items():
        ref = load()
        S.build(cfg, arm, ref, torch.device("cpu"))
        mine = load()
        S.set_weights(mine, T.hybrid(pack, c, s), pack["onq_rest" if g else "rest"], G)
        assert torch.equal(weights(ref), weights(mine)), arm
    on, off = load(), load()
    info = T.build(cfg, "A_s2_c0s0g1", on, torch.device("cpu"))
    S.build(cfg, "A_start", off, torch.device("cpu"))
    assert info["gain_tensors_differing"] > 0 and not info["differing_not_norm"], info
    names = [n for (n, a), b in zip(on.named_parameters(), off.parameters()) if not torch.equal(a, b)]
    assert names and all("norm" in n for n in names), names


def run(script, tmp, cfg):
    json.dump(cfg, open(os.path.join(tmp, "e1_params.json"), "w"))
    return subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=tmp, capture_output=True, text=True,
                          timeout=900)


def test_end_to_end(tmp, model_dir, start_dir, onq_dir):
    cfg = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, test=True, group_size=G, math_n=6, swap_n=4,
               math_max_tokens=40, forced_max_tokens=8, batch_size=4, calib_n=4, calib_seqlen=64, refit_n=4,
               out_dir="e1_results", stage="s2-swap", n_boot=200)
    out = os.path.join(tmp, "e1_results")
    p = run("run_s2_with_fakes.py", tmp, cfg)
    assert p.returncode != 0 and "S1 results missing" in p.stderr, p.stdout + p.stderr
    p = run("run_s1_with_fakes.py", tmp, {**cfg, "stage": "s1"})
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    s1_files = {a: open(os.path.join(out, a + ".json")).read() for a in S.ARMS}
    os.remove(os.path.join(out, "data", "pack.pt"))           # as the S1 notebook does

    p = run("run_s2_with_fakes.py", tmp, cfg)                 # a random model has no gap: the gate holds
    assert p.returncode == 0 and "gate not met" in p.stdout, p.stdout + p.stderr
    assert not os.path.exists(os.path.join(out, "data", "pack.pt"))
    p = run("run_s2_with_fakes.py", tmp, {**cfg, "force": True, "swap_n": 3})
    assert p.returncode != 0 and "protocol differs" in p.stderr, p.stderr

    p = run("run_s2_with_fakes.py", tmp, {**cfg, "force": True})
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    n = len(json.load(open(os.path.join(out, "data", "eval.json"))))     # stratified: may be under math_n
    for a in T.DEFAULT_ARMS:
        r = json.load(open(os.path.join(out, a + ".json")))
        assert r["math"]["n"] == (n - 4 if "_top_" in a else n), (a, r["math"]["n"])
    assert all(open(os.path.join(out, a + ".json")).read() == v for a, v in s1_files.items()), "S1 results rewritten"
    d = json.load(open(os.path.join(out, "decision_s2.json")))
    assert len(d["cells"]) == 8 and all(v["n"] == n for v in d["cells"].values()), d["cells"]
    assert set(d["refits"]) == {"c0g0", "c1g0", "c1g1"} and d["factorial"]["n"] == n and "claim" in d, d
    again = run("run_s2_with_fakes.py", tmp, {**cfg, "force": True})
    assert again.returncode == 0 and " start A_" not in again.stdout, again.stdout[-2000:]


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_factorial_rules(); print("ok factorial rules")
    test_boundaries_and_checker(); print("ok gate boundary and answer-checker self-test")
    test_shapley_sums_to_gap(); print("ok shapley")
    test_refit_rules_and_claim(); print("ok refit rules")
    with tempfile.TemporaryDirectory() as tmp:
        md, sd, od = (os.path.join(tmp, n) for n in ("tiny", "start", "onq"))
        fakes.make_model(md)
        make_checkpoints(md, sd, od)
        f = os.path.join(od, "model.safetensors")            # give OnQ its own norm gains, as the real one has
        state = load_file(f)
        state = {k: (v * 1.02 if "norm" in k else v).contiguous() for k, v in state.items()}
        save_file(state, f, metadata={"format": "pt"})
        test_cpu_solve_and_bounds(tmp); print("ok cpu solve, gap bounds, remaining")
        test_hybrids_match_s1(tmp, md, sd, od); print("ok hybrids match S1")
        test_end_to_end(tmp, md, sd, od); print("ok end to end + gate + resume")
        os.makedirs(os.path.join(tmp, "cut"))
        test_finish_s1(os.path.join(tmp, "cut"), md, sd, od); print("ok finishes S1's arms")
    print("all tests passed")
