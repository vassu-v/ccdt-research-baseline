"""CPU tests for the E2 runner: decontamination, one full run, resume from an attached output,
the time budget, kernel metadata and the notebook. Tiny random model, no GPU, no network.
Run:  python3 scripts/tests/test_e2_run_cpu.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import torch  # noqa: E402

import e2_run as R  # noqa: E402
from test_s1_cpu import make_checkpoints  # noqa: E402


def test_decontaminate():
    test = ["Let x be a positive integer such that x squared plus one is prime, find x.", "Compute 2*3."]
    train = ["Compute 2*3!", "Warmup. Let x be a positive integer such that x squared plus one is prime. Go.",
             "Compute 4*5.", ""]
    assert R.decontaminate(train, test) == ["Compute 4*5."]


def acc(k, n=200):
    return {f"p{i}": float(i < k) for i in range(n)}


def result(d, arm, per, **extra):
    os.makedirs(d, exist_ok=True)
    json.dump(dict(arm=arm, per_problem_math=per, math=dict(accuracy=sum(per.values()) / len(per)), **extra),
              open(os.path.join(d, arm + ".json"), "w"))


def synthetic(tmp, name, **over):
    cfg = {**R.CFG, "out_dir": os.path.join(tmp, name), "input_dir": os.path.join(tmp, name, "in"), **over}
    os.makedirs(cfg["out_dir"])
    R.write_json(dict(fingerprint="x", tokens=0), os.path.join(cfg["out_dir"], "e2_manifest.json"))
    return cfg


def attach(cfg, k_start, k_onq, fp="s1", sub="s1", **protocol):
    keys = {k: cfg[k] for k in ("model_id", "start_id", "onq_id", "math_n", "math_max_tokens", "temperature",
                                "top_p", "loop_stop", "seed")}
    for arm, k in (("A_start", k_start), ("A_onq", k_onq)):
        result(os.path.join(cfg["input_dir"], sub), arm, acc(k), fingerprint=fp, protocol={**keys, **protocol})


def refused(f, *a, text):
    try:
        f(*a)
    except SystemExit as e:
        assert text in str(e), e
        return
    raise AssertionError(f"not refused: {text}")


def test_s1_checks(tmp):
    """Findings 1 and 6: the validity gate, and which S1 files count."""
    cfg = synthetic(tmp, "gate")
    attach(cfg, 40, 100)                                      # exactly 30 points
    assert not R.s1_gate(cfg) and cfg["math_n"] == 200 and set(R.s1_results(cfg)) == {"A_start", "A_onq"}
    for name, start, onq in (("mid", 40, 99), ("low", 90, 120)):      # 29.5 points; exactly 15 (0.6 - 0.45)
        cfg = synthetic(tmp, name)
        attach(cfg, start, onq)
        assert R.s1_gate(cfg) and cfg["math_n"] == 500, name
        assert R.s1_results(cfg) == {}                        # the 200-problem files are not E2's references
    cfg = synthetic(tmp, "stop")
    attach(cfg, 40, 69)
    refused(R.s1_gate, cfg, text="STOP")
    for key in ("start_id", "onq_id"):
        cfg = synthetic(tmp, key)
        attach(cfg, 40, 100, **{key: "another/checkpoint"})
        assert R.s1_results(cfg) == {}, key
    cfg = synthetic(tmp, "mixed")
    attach(cfg, 40, 100)
    result(os.path.join(cfg["input_dir"], "other"), "A_refit", acc(50), fingerprint="s1b",
           protocol=R.s1_results(cfg)["A_onq"]["protocol"])
    refused(R.s1_results, cfg, text="different code")


def test_budget_and_verdicts(tmp):
    """Findings 2 and 5: one +50% extension with a moved half checkpoint, then a final verdict; rho = 0.3."""
    cfg = synthetic(tmp, "budget", train_tokens=300)
    out = cfg["out_dir"]
    man = os.path.join(out, "e2_manifest.json")
    R.set_budget(cfg)
    R.write_json(dict(R.read_json(man), tokens=310), man)
    for name, tokens in (("on_half.pt", 160), ("on_34.pt", 230)):
        torch.save(dict(tokens=tokens), os.path.join(out, name))
    R.set_budget(cfg)                                         # an ordinary resume
    for bad in (301, 900):
        refused(R.set_budget, dict(cfg, train_tokens=bad), text="only +50%")
    R.set_budget(dict(cfg, train_tokens=450))
    assert torch.load(os.path.join(out, "on_half.pt"))["tokens"] == 230 and R.read_json(man)["extended"]
    R.set_budget(dict(cfg, train_tokens=450))
    refused(R.set_budget, dict(cfg, train_tokens=675), text="already used")

    def verdict(name, on, half, extended=False):
        cfg = synthetic(tmp, name)
        attach(cfg, 40, 100)
        for arm, k in (("ON", on), ("ON_half", half)):
            result(cfg["out_dir"], arm, acc(k), fingerprint=None)
        if extended:
            R.write_json(dict(fingerprint="x", tokens=1, extended=True),
                         os.path.join(cfg["out_dir"], "e2_manifest.json"))
        return R.analyse(cfg)["verdict"]

    assert verdict("v03", 58, 58).startswith("not killed")    # rho is 0.29999999999999993
    assert verdict("flat", 56, 56) == "KILL scale-only"
    assert "one extension" in verdict("rising", 56, 40)
    assert verdict("final", 56, 40, extended=True).startswith("GRAY")


def run(cwd, over, env=None, ok=True):
    json.dump(over, open(os.path.join(cwd, "e1_params.json"), "w"))
    p = subprocess.run([sys.executable, os.path.join(HERE, "run_e2_with_fakes.py")], cwd=cwd, capture_output=True,
                       text=True, timeout=1500, env=dict(os.environ, **(env or {})))
    assert (p.returncode == 0) == ok, p.stdout[-5000:] + p.stderr[-5000:]
    return p.stdout + p.stderr


def load(d, name):
    return json.load(open(os.path.join(d, "e2_results", name)))


def test_runs(tmp, model_dir, start_dir):
    onq_dir = os.path.join(tmp, "onq")
    cfg = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, test=True, group_size=32, math_n=6, half_n=4,
               math_max_tokens=24, batch_size=4, train_prompts_n=40, train_prompts_skip=0, sweep_pool=8,
               sweep_lrs=[1e-3, 1e-2], sweep_tokens=120, heldout_tokens=60, trace_max_new=24, train_tokens=150,
               probe_len=64, input_dir=os.path.join(tmp, "nothing"), pack_path="pack.pt",
               train=dict(buffer=4, updates=2, gen_batch=4, max_new_schedule=[[0, 16]]))
    s1, s2, s3 = (os.path.join(tmp, n) for n in ("s1", "s2", "s3"))
    for d in (s1, s2, s3):
        os.makedirs(d)
    out = run(s1, cfg)
    sweep = load(s1, "sweep.json")
    assert set(sweep["loss"]) == {"0.001", "0.01"} and sweep["lr_theta"] in (1e-3, 1e-2), sweep
    tokens = load(s1, "e2_manifest.json")["tokens"]
    assert tokens >= 150 and "memory probe" in out, (tokens, out[-2000:])
    n = len(load(s1, "data/eval.json"))                       # the stratified subset may be below math_n
    for a in R.ARMS:
        r = load(s1, a + ".json")
        assert r["math"]["n"] == (4 if a == "ON_half" else n), (a, r["math"])
    assert load(s1, "ON_half.json")["trained_tokens"] <= load(s1, "ON.json")["trained_tokens"]
    assert "not found" in load(s1, "decision.json")["note"]
    again = run(s1, cfg)
    assert " start ON" not in again and "round" not in again.replace("run_", ""), again[-2000:]

    # second session: the first one's output attached read-only, S1 results beside it, more training
    inp = os.path.join(tmp, "input")
    shutil.copytree(os.path.join(s1, "e2_results"), os.path.join(inp, "notebooks", "u", "e2", "e2_results"))
    ids = [r["uid"] for r in load(s1, "data/eval.json")]
    keys = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, math_n=6, math_max_tokens=24,
                temperature=0.6, top_p=0.95, loop_stop=True, seed=0)
    for arm, hit in (("A_start", 0.0), ("A_onq", 1.0)):
        d = os.path.join(inp, "s1", "e1_results")
        os.makedirs(d, exist_ok=True)
        json.dump(dict(arm=arm, protocol=keys, math=dict(accuracy=hit), per_problem_math={k: hit for k in ids}),
                  open(os.path.join(d, arm + ".json"), "w"))
    for root, _, files in os.walk(inp):
        for f in files:
            os.chmod(os.path.join(root, f), 0o444)
    assert tokens < 225, tokens                               # so that the +50% extension still trains
    snap = torch.load(os.path.join(s1, "e2_results", "on_34.pt"))["tokens"]
    more = dict(cfg, input_dir=inp, require_resume=True, train_tokens=225)
    out = run(s2, more)
    assert "restored from" in out and "resumed at round" in out, out[-3000:]
    assert load(s2, "e2_manifest.json")["tokens"] > tokens
    h1, h2 = load(s1, "history.json"), load(s2, "history.json")
    assert h2[:len(h1)] == h1 and len(h2) > len(h1)
    assert load(s2, "e2_manifest.json")["extended"] and load(s2, "ON_half.json")["trained_tokens"] == snap
    assert load(s2, "ON.json")["trained_tokens"] > load(s1, "ON.json")["trained_tokens"]      # re-evaluated
    d = load(s2, "decision.json")
    assert d["rho"] is not None and "verdict" in d, d

    # guards: nothing attached, or an output made with other settings
    assert "require_resume" in run(s3, dict(cfg, require_resume=True), ok=False)
    assert "other code or settings" in run(s3, dict(more, math_n=5), ok=False)

    # S1 gap of 20 points: the final evals use big_n problems and the reference arms are run on them
    s5, inp5 = os.path.join(tmp, "s5"), os.path.join(tmp, "input5")
    os.makedirs(s5)
    for arm, hit in (("A_start", 0.0), ("A_onq", 0.2)):
        result(os.path.join(inp5, "e1_results"), arm, {k: hit for k in ids}, protocol=keys)
    big = dict(cfg, sweep_lrs=[], input_dir=inp5, big_n=10,
               s1_over=dict(calib_n=4, calib_seqlen=64, refit_n=4, forced_max_tokens=8))
    out = run(s5, big)
    n10 = len(load(s5, "data/eval.json"))
    assert n10 > n and load(s5, "ON.json")["math"]["n"] == n10, (n, n10, out[-3000:])
    for arm in R.REFS:
        assert load(s5, f"s1/{arm}.json")["math"]["n"] == n10, arm
    d = load(s5, "decision.json")
    assert d["math_n"] == 10 and "on_minus_start" in d and "on_minus_refit" in d, d
    assert " start A_" not in run(s5, big)

    # budget already spent: exits cleanly, no training, nothing claimed
    s4 = os.path.join(tmp, "s4")
    os.makedirs(s4)
    out = run(s4, dict(cfg, sweep_lrs=[], budget_hours=1.0), env=dict(E2_T0=str(time.time() - 7200)))
    assert "start another session" in out and load(s4, "e2_manifest.json")["tokens"] == 0, out[-3000:]


def test_bundle_and_notebook(tmp):
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_e2_notebook.py")], check=True,
                   capture_output=True)
    for name in ("e2-smoke", "e2-smoke-resume", "e2", "e2-s2"):
        c = json.load(open(os.path.join(ROOT, "kaggle", f"topic-b-{name}.json")))
        R_cfg = os.path.join(tmp, "p.json")
        json.dump(c["params"], open(R_cfg, "w"))
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            R.load_cfg(R_cfg)                                     # no unknown settings
        finally:
            os.chdir(cwd)
        out = os.path.join(tmp, "b", name)
        subprocess.run([sys.executable, "scripts/kaggle_bundle.py", c["notebook"], "--slug", c["slug"], "--user", "u",
                        "--out", out], cwd=ROOT, check=True, capture_output=True)
        meta = json.load(open(os.path.join(out, "kernel-metadata.json")))
        assert meta["kernel_sources"] == [f"u/{s}" for s in c["kernel_sources"]], meta
        assert meta["machine_shape"] == "NvidiaTeslaT4"
    smoke, resume = (json.load(open(os.path.join(ROOT, "kaggle", f"topic-b-e2-{n}.json")))["params"]
                     for n in ("smoke", "smoke-resume"))
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        fps = []
        for p in (smoke, resume):
            json.dump(p, open("p.json", "w"))
            fps.append(R.run_fingerprint(R.load_cfg("p.json")))
    finally:
        os.chdir(cwd)
    assert fps[0] == fps[1], "the resume smoke could not resume the smoke"
    nb = json.load(open(os.path.join(ROOT, "notebooks", "E2_scale_opd.ipynb")))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            compile(src.split("\n", 1)[1] if src.startswith("%%") else src, "cell", "exec")


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_decontaminate(); print("ok decontamination")
    with tempfile.TemporaryDirectory() as tmp:
        test_s1_checks(tmp); print("ok S1 validity gate and S1 file checks")
        test_budget_and_verdicts(tmp); print("ok extension budget and verdict boundaries")
    with tempfile.TemporaryDirectory() as tmp:
        md, sd, od = (os.path.join(tmp, n) for n in ("tiny", "start", "onq"))
        fakes.make_model(md)
        make_checkpoints(md, sd, od)
        test_bundle_and_notebook(tmp); print("ok kernel metadata and notebook")
        test_runs(tmp, md, sd); print("ok end to end, resume, guards, time budget")
    print("all tests passed")
