"""CPU tests for the E2 FULL arm (scripts/e2_full.py): the straight-through linear and its gradients,
the latent Adam, resume, the gates, and one run on top of an ON run's output. Tiny random model,
no GPU, no network. They check plumbing and math, not anything about reasoning quality.
Run:  python3 scripts/tests/test_e2_full_cpu.py
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import e1_lib as L  # noqa: E402
import e2_full as F  # noqa: E402
import e2_scale_opd as E2  # noqa: E402
import s1_run as S  # noqa: E402
from test_e2_cpu import CPU, G, load, logits, start_from_checkpoint  # noqa: E402
from test_s1_cpu import make_checkpoints  # noqa: E402


def latents_of(state_dir, quant):
    state = S.read_state(state_dir)
    return {n: state[n + ".weight"].float().clone() for n in quant}


def full_student(model_dir, start_dir, dtype=torch.float32):
    quant, rest = start_from_checkpoint(model_dir, start_dir)
    student = load(model_dir, dtype)
    E2.build_student_from_codes(student, quant, rest, G, CPU)
    latents = latents_of(start_dir, quant)
    F.make_full(student, quant, latents)
    return student, latents, quant, rest


def test_init_and_gradients(model_dir, start_dir, calib):
    """At the start FULL is the ON student; its gradients are those of an explicit LSQ expression."""
    for dtype in (torch.float32, torch.float16):
        student, latents, quant, rest = full_student(model_dir, start_dir, dtype)
        on = load(model_dir, dtype)
        E2.build_student_from_codes(on, quant, rest, G, CPU)
        for n, m in F.full_modules(student).items():
            assert torch.equal(m.codes, on.get_submodule(n).codes), (dtype, n)
        assert torch.equal(logits(student, calib[:1]), logits(on, calib[:1])), dtype

    student, latents, _, _ = full_student(model_dir, start_dir)
    name, m = next(iter(F.full_modules(student).items()))
    lat = latents[name].clone()
    lat[0, :8] += 100.0                                            # clipped above
    lat[1, :8] -= 100.0                                            # clipped below
    with torch.no_grad():
        m.theta.add_(torch.randn(m.theta.shape, generator=torch.Generator().manual_seed(1)) * 0.3)
    m.set_latent(lat)
    assert int((m.resid == -128).sum()) >= 16
    m.theta.requires_grad_(True)
    m.gw = None
    probe0 = torch.randn(m.codes.shape, generator=torch.Generator().manual_seed(3))
    (m.weight_rotated() * probe0).sum().backward()                 # default: dw/ds = code
    plain = (probe0 * m.codes.float()).reshape(m.theta.shape[0], -1, G).sum(-1) * m.scales().detach()
    assert torch.allclose(m.theta.grad, plain, atol=1e-6)
    m.theta.grad, m.gw = None, None
    m.lsq_scale_grad = True
    probe = torch.randn(m.codes.shape, generator=torch.Generator().manual_seed(2))
    (m.weight_rotated() * probe).sum().backward()

    theta = m.theta.detach().clone().requires_grad_(True)
    latent = lat.clone().requires_grad_(True)
    s = (m.scale0 * torch.exp(theta)).repeat_interleave(G, 1)
    z = m.zero.float().repeat_interleave(G, 1)
    x = latent / s + z
    x = x.clamp(0, 3)                                              # zero gradient outside, identity inside
    q = x + ((latent.detach() / s.detach()).round() + z).clamp(0, 3) - x.detach()
    w = s * (q - z)
    assert torch.allclose(w.detach(), E2.ScaleLinear.weight_rotated(m).detach(), atol=1e-6)
    (w * probe).sum().backward()
    assert torch.allclose(m.gw, probe)
    assert torch.allclose(m.gw * (m.resid != -128), latent.grad, atol=1e-5)
    assert torch.allclose(m.theta.grad, theta.grad, atol=1e-2 * float(theta.grad.abs().max()))


def test_latent_adam():
    """fp32 moments give torch's Adam; bf16 moments stay close; stochastic rounding keeps the mean."""
    g = torch.Generator().manual_seed(0)
    start = torch.randn(64, 32, generator=g) * 0.02
    ref = start.clone().requires_grad_(True)
    opt = torch.optim.AdamW([ref], lr=1e-3, eps=1e-12, weight_decay=0.0)
    a = F.LatentAdam({"w": start.clone()}, 1e-3, 1e-12, "float32", 0)
    b = F.LatentAdam({"w": start.clone()}, 1e-3, 1e-12, "bfloat16", 0)
    base = torch.randn(64, 32, generator=g) * 1e-6
    for _ in range(300):
        grad = base + torch.randn(64, 32, generator=g) * 1e-6
        ref.grad = grad.clone()
        opt.step()
        for o in (a, b):
            o.t += 1
            o.update(0, "w", grad.clone())
    moved = (ref.detach() - start).abs().mean()
    assert torch.allclose(a.latents["w"], ref.detach(), atol=1e-6)
    assert (b.latents["w"] - ref.detach()).abs().mean() < 0.02 * moved, moved
    vb, va = b.v["w"].float(), a.v["w"]
    assert 0.9 < float((vb / va).mean()) < 1.1, float((vb / va).mean())

    x = torch.full((200000,), 1.0 + 2 ** -10)                      # between two bf16 values
    y = F.round_stochastic(x, torch.Generator().manual_seed(0)).float()
    assert set(y.unique().tolist()) <= {1.0, 1.0 + 2 ** -7} and abs(float(y.mean()) - float(x[0])) < 1e-4
    q = torch.randint(0, 4, (7, 9), generator=g).to(torch.uint8)
    assert torch.equal(F.unpack2(F.pack2(q), q.shape), q)


def test_train_and_resume(tmp, model_dir, start_dir, teacher, tok, calib):
    prompts = [L.build_prompt(tok, f"Compute {i}*3.") for i in range(20)]
    tc = dict(E2.CFG, buffer=4, updates=2, lr_theta=1e-2, lr_norm=1e-3, gen_batch=4, temperature=0.8,
              max_new_schedule=[[0, 16]], seed=0)

    def run(out, target, half_at=1):
        student, latents, quant, rest = full_student(model_dir, start_dir)
        os.makedirs(out, exist_ok=True)
        pack = os.path.join(out, "pack.tmp")
        torch.save(dict(start=quant, rest=rest), pack)
        cfg = dict(F.CFG, out_dir=out, group_size=G, pack_path=pack, save_every=1, state_dtype="bfloat16")
        hist = F.train_loop(cfg, student, teacher, latents, tok, prompts, tc, 3e-3, target, half_at, set(),
                            log=lambda *_: None)
        return student, latents, hist, quant, rest

    one = os.path.join(tmp, "one")
    _, _, h1, _, _ = run(one, 1)                                   # one round
    assert len(h1) == 1
    total = h1[0]["tokens"]
    a_dir = os.path.join(tmp, "a")
    sa, la, ha, quant, rest = run(a_dir, 2 * total + 1, half_at=total)
    sb, lb, hb, _, _ = run(one, 2 * total + 1, half_at=total)
    assert len(ha) == len(hb) >= 2
    for x, y in zip(ha, hb):
        assert {k: v for k, v in x.items() if not k.endswith("seconds")} == {k: v for k, v in y.items()
                                                                              if not k.endswith("seconds")}
    for n in la:
        assert torch.equal(la[n], lb[n]), n
    assert ha[-1]["codes_changed"] > 0 and ha[-1]["updates"] == 2 and ha[-1]["latent_grad_norm"] > 0, ha[-1]
    assert torch.load(os.path.join(a_dir, "full_half.pt"))["tokens"] <= sum(h["tokens"] for h in ha)

    # the compact state rebuilds the trained model
    again = load(model_dir)
    E2.build_student_from_codes(again, quant, rest, G, CPU)
    F.attach_zero(again, quant)
    E2.trainable_parameters(again)
    F.load_model_state(again, torch.load(os.path.join(a_dir, "full.pt")))
    E2.set_weight_cache(sa, False)
    assert torch.equal(logits(again, calib[:1]), logits(sa, calib[:1]))

    # died during the last save, before the manifest: the next session brings it up to date (finding 3)
    man = os.path.join(a_dir, F.MANIFEST)
    done = sum(h["tokens"] for h in ha)
    json.dump(dict(fingerprint="x", tokens=0), open(man, "w"))
    os.remove(os.path.join(a_dir, "full.pt"))
    run(a_dir, 2 * total + 1, half_at=total)
    assert json.load(open(man)) == dict(fingerprint="x", tokens=done) and os.path.exists(os.path.join(a_dir, "full.pt"))

    # a write killed half way leaves the old checkpoint loadable (finding 4)
    real, cfg = torch.save, dict(F.CFG, out_dir=a_dir)

    def dies(obj, path):
        with open(path, "wb") as f:
            f.write(b"half")
        raise KeyboardInterrupt

    for name in (F.RESUME, F.MOMENTS):
        torch.save = dies
        try:
            F.save_atomic(cfg, {}, name)
        except KeyboardInterrupt:
            pass
        finally:
            torch.save = real
        assert torch.load(os.path.join(a_dir, name))["step"] == len(ha), name
    # killed between the two files, or during the very first save: still resumes
    mom = torch.load(os.path.join(a_dir, F.MOMENTS))
    torch.save(dict(mom, step=0), os.path.join(a_dir, F.MOMENTS))
    assert len(run(a_dir, done + 1, half_at=total)[2]) == len(ha) + 1
    assert not os.path.exists(os.path.join(a_dir, F.RESUME + ".tmp"))
    os.remove(os.path.join(a_dir, F.MOMENTS))
    assert len(run(a_dir, done + 2 * 4 * 16 + 1, half_at=total)[2]) > len(ha) + 1     # 2+ rounds of at most 64


def test_loss_decreases(model_dir, start_dir, teacher, calib):
    student, latents, _, _ = full_student(model_dir, start_dir)
    params = E2.trainable_parameters(student)
    rolls = [{"ids": calib[i, :64], "prompt_len": 8} for i in range(4)]

    def loss():
        with torch.no_grad():
            parts = [E2.sequence_loss(student, teacher, r["ids"], r["prompt_len"], "dkl", backward=False)
                     for r in rolls]
        return sum(p[0] for p in parts) / sum(p[1] for p in parts)

    before = loss()
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    lopt = F.LatentAdam(latents, 2e-3, 1e-12, "bfloat16", 0)
    E2.set_checkpointing(student, True)
    for _ in range(30):
        info = F.full_step(student, teacher, params, opt, lopt, rolls, "dkl", 1.0)
        assert not info["skipped"]
    E2.set_checkpointing(student, False)
    after = loss()
    print(f"  toy loss {before:.4f} -> {after:.4f}")
    assert after < 0.8 * before, (before, after)
    assert all(m.gw is None for m in F.full_modules(student).values())


def test_gates():
    ids = [f"p{i}" for i in range(200)]
    acc = lambda k: {u: float(i < k) for i, u in enumerate(ids)}   # k of 200 right
    base, onq = acc(50), acc(130)
    d = F.gates(acc(100), acc(106), base, onq, acc(80), acc(98), acc(60))
    assert d["verdict"] == ["GO"] and abs(d["rho"] - 0.625) < 1e-9, d
    d = F.gates(acc(100), acc(110), base, onq, acc(80), acc(98))   # FULL exactly 5 points ahead
    assert d["verdict"] == ["KILL equal-budget claim"], d
    d = F.gates(acc(100), acc(107), base, onq, acc(80), acc(98))   # 3.5 ahead: no kill, no GO
    assert d["verdict"][0].startswith("GRAY"), d
    d = F.gates(acc(100), acc(106), base, onq, acc(95), acc(98))   # not 5 points over the refit
    assert d["verdict"][0].startswith("GRAY"), d
    d = F.gates(acc(60), acc(100), base, onq, acc(55), acc(58))
    assert d["verdict"] == ["KILL equal-budget claim", "KILL scale-only"], d
    d = F.gates(acc(60), acc(62), base, onq, acc(55), acc(48))
    assert "extension" in d["verdict"][0], d
    d = F.gates(acc(100), acc(106), base, onq, None, acc(98), acc(90))
    assert d["verdict"] == ["incomplete"] and "change the claim" in d["mechanism"], d
    assert "S1" in F.gates(acc(100), acc(104))["missing"]
    # rho is 0.29999999999999993 here: not below 0.3 (finding 5)
    d = F.gates(acc(58), acc(60), acc(40), acc(100), acc(30), acc(58))
    assert d["rho"] < 0.3 and d["verdict"][0].startswith("GRAY"), d
    d = F.gates(acc(60), acc(62), base, onq, acc(55), acc(48), extended=True)     # finding 2: final
    assert d["verdict"][0].startswith("GRAY") and "extension" in d["verdict"][0], d


def run(script, cwd, over, ok=True):
    json.dump(over, open(os.path.join(cwd, "e1_params.json"), "w"))
    p = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=cwd, capture_output=True, text=True,
                       timeout=1500)
    assert (p.returncode == 0) == ok, p.stdout[-5000:] + p.stderr[-5000:]
    return p.stdout + p.stderr


def rd(d, name):
    return json.load(open(os.path.join(d, "e2_full_results", name)))


def test_runs(tmp, model_dir, start_dir):
    onq_dir = os.path.join(tmp, "onq")
    shared = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, group_size=32, math_n=6, half_n=4, math_max_tokens=24,
                  batch_size=4, probe_len=64, test=True)
    on_cfg = dict(shared, train_prompts_n=40, train_prompts_skip=0, sweep_pool=8, sweep_lrs=[1e-3], sweep_tokens=120,
                  heldout_tokens=60, trace_max_new=24, train_tokens=150, input_dir=os.path.join(tmp, "nothing"),
                  pack_path="pack.pt", train=dict(buffer=4, updates=2, gen_batch=4, max_new_schedule=[[0, 16]]))
    on, s1, s2, s3 = (os.path.join(tmp, n) for n in ("on", "full1", "full2", "full3"))
    for d in (on, s1, s2, s3):
        os.makedirs(d)
    run("run_e2_with_fakes.py", on, on_cfg)

    inp = os.path.join(tmp, "input")
    shutil.copytree(os.path.join(on, "e2_results"), os.path.join(inp, "e2", "e2_results"))
    uids = [r["uid"] for r in json.load(open(os.path.join(inp, "e2", "e2_results", "data", "eval.json")))]
    keys = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, math_n=6, math_max_tokens=24,
                temperature=0.6, top_p=0.95, loop_stop=True, seed=0)
    for arm, hit in (("A_start", 0.0), ("A_onq", 1.0), ("A_refit", 0.0)):
        d = os.path.join(inp, "s1", "e1_results")
        os.makedirs(d, exist_ok=True)
        json.dump(dict(arm=arm, protocol=keys, math=dict(accuracy=hit), per_problem_math={u: hit for u in uids}),
                  open(os.path.join(d, arm + ".json"), "w"))

    cfg = dict(shared, input_dir=inp, pack_path="pack.pt", latent_path="latents.pt",
               lrs_latent=[1e-4, 1e-3], save_every=1, gen_batch=4, keep_checkpoint=True)
    assert "no ON run" in run("run_e2_full_with_fakes.py", s3, dict(cfg, input_dir=os.path.join(tmp, "x")), ok=False)
    s4 = os.path.join(tmp, "full4")                               # fresh: s3 already holds a fingerprint
    os.makedirs(s4)
    assert "other settings" in run("run_e2_full_with_fakes.py", s4, dict(cfg, math_max_tokens=25), ok=False)

    # first session stops after the sweep (no time left for training), the second resumes and finishes
    out = run("run_e2_full_with_fakes.py", s1, cfg)
    sweep = rd(s1, "sweep_latent.json")
    assert set(sweep["loss"]) == {"0.0001", "0.001"} and sweep["lr_latent"] in (1e-4, 1e-3), sweep
    info = rd(s1, "on/on_info.json")
    assert rd(s1, "e2_full_manifest.json")["tokens"] >= info["tokens"] and "memory probe" in out, out[-3000:]
    n = len(uids)
    assert rd(s1, "FULL.json")["math"]["n"] == n and rd(s1, "FULL_half.json")["math"]["n"] == 4
    d = rd(s1, "decision.json")
    assert d["rho"] is not None and d["verdict"] and "full_half_to_full" in d and "on_half_to_full" in d, d
    assert os.path.exists(os.path.join(s1, "e2_full_results", "full_resume.pt"))
    again = run("run_e2_full_with_fakes.py", s1, cfg)
    assert " start FULL" not in again and "'step'" not in again, again[-2000:]

    # resume from an attached, read-only, unfinished output: pretend ON trained more
    inp2 = os.path.join(tmp, "input2")
    shutil.copytree(os.path.join(s1, "e2_full_results"), os.path.join(inp2, "u", "full", "e2_full_results"))
    shutil.copytree(os.path.join(inp, "s1"), os.path.join(inp2, "s1"))
    f = os.path.join(inp2, "u", "full", "e2_full_results", "on", "on_info.json")
    info["tokens"] = rd(s1, "e2_full_manifest.json")["tokens"] + 1
    json.dump(info, open(f, "w"))
    for root, _, files in os.walk(inp2):
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)
    out = run("run_e2_full_with_fakes.py", s2, dict(cfg, input_dir=inp2, require_resume=True, keep_checkpoint=False))
    assert "restored from" in out and "resumed at round" in out, out[-3000:]
    h1, h2 = rd(s1, "history.json"), rd(s2, "history.json")
    assert h2[:len(h1)] == h1 and len(h2) == len(h1) + 1
    assert rd(s2, "FULL.json")["trained_tokens"] > rd(s1, "FULL.json")["trained_tokens"]
    assert not os.path.exists(os.path.join(s2, "e2_full_results", "full_resume.pt"))
    assert not os.path.exists(os.path.join(s2, "e2_full_results", "full_moments.pt"))


def test_bundle_and_notebook(tmp):
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_e2_full_notebook.py")], check=True,
                   capture_output=True)
    for name in ("e2-full-smoke", "e2-full", "e2-full-s2"):
        c = json.load(open(os.path.join(ROOT, "kaggle", f"topic-b-{name}.json")))
        p = os.path.join(tmp, "p.json")
        json.dump(c["params"], open(p, "w"))
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            F.load_cfg(p)                                          # no unknown settings
        finally:
            os.chdir(cwd)
        out = os.path.join(tmp, "b", name)
        subprocess.run([sys.executable, "scripts/kaggle_bundle.py", c["notebook"], "--slug", c["slug"], "--user", "u",
                        "--out", out], cwd=ROOT, check=True, capture_output=True)
        meta = json.load(open(os.path.join(out, "kernel-metadata.json")))
        assert meta["kernel_sources"] == [f"u/{s}" for s in c["kernel_sources"]], meta
    nb = json.load(open(os.path.join(ROOT, "notebooks", "E2_full.ipynb")))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            compile(src.split("\n", 1)[1] if src.startswith("%%") else src, "cell", "exec")


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_latent_adam(); print("ok latent adam, stochastic rounding, 2-bit packing")
    test_gates(); print("ok gates")
    with tempfile.TemporaryDirectory() as tmp:
        md, sd, od = (os.path.join(tmp, n) for n in ("tiny", "start", "onq"))
        fakes.make_model(md)
        make_checkpoints(md, sd, od)
        tok = AutoTokenizer.from_pretrained(md)
        teacher = load(md)
        calib = torch.randint(0, teacher.config.vocab_size, (4, 64), generator=torch.Generator().manual_seed(0))
        test_init_and_gradients(md, sd, calib); print("ok start = ON, LSQ gradients")
        test_loss_decreases(md, sd, teacher, calib); print("ok loss decreases")
        test_train_and_resume(tmp, md, sd, teacher, tok, calib); print("ok resume = uninterrupted, compact state")
        test_bundle_and_notebook(tmp); print("ok kernel metadata and notebook")
        test_runs(tmp, md, sd); print("ok end to end on an ON output, resume, guards")
    print("all tests passed")
