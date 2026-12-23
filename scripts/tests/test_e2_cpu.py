"""CPU tests for E2 (scripts/e2_scale_opd.py) on the tiny random model of fakes.py. No GPU, no network.
Run:  python3 scripts/tests/test_e2_cpu.py
They check plumbing and math, not anything about reasoning quality.
"""
import copy
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import e1_lib as L  # noqa: E402
import e2_scale_opd as E2  # noqa: E402
import s1_run as S  # noqa: E402
from test_s1_cpu import make_checkpoints  # noqa: E402

G = 32
CPU = torch.device("cpu")
QUIET = lambda *_: None


def linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, E2.ScaleLinear)}


def logits(model, x):
    with torch.no_grad():
        return model(x, use_cache=False).logits


def test_quantizer_match(teacher, calib):
    """For every rotation / GPTQ variant the student's dense weights are E1's quantized weights."""
    x = calib[:1]
    for method, rotate, act in [("gptq", "none", True), ("gptq", "none", False), ("gptq", "in", True),
                                ("gptq", "both", True), ("gptq", "both", False), ("rtn", "both", True)]:
        tag = (method, rotate, act)
        arm = L.ArmConfig("t", method=method, spec=L.QSpec(2, G), rotate=rotate, act_order=act)
        ref, again, student = (copy.deepcopy(teacher) for _ in range(3))
        L.quantize_model(ref, calib, arm, CPU, log=QUIET)
        got = {}
        L.quantize_model(again, calib, arm, CPU, log=QUIET, collect=got)
        for (n, a), (_, b) in zip(ref.named_parameters(), again.named_parameters()):
            assert torch.equal(a, b), (tag, "collect changed the quantizer output", n)
        E2.build_student(student, calib, arm, CPU, log=QUIET)
        mods = linears(student)
        assert len(mods) == 3 * len(L.LINEAR_NAMES) == len(got), (tag, len(mods))
        for n, m in mods.items():
            want = ref.get_submodule(n).weight
            assert torch.allclose(m.dense_weight(), want, rtol=0, atol=1e-6), (tag, n)
            assert int(m.codes.abs().max()) <= 3, (tag, n)
        want = logits(ref, x)
        uncached = logits(student, x)
        E2.set_weight_cache(student, True)
        cached = logits(student, x)
        assert all(m._cache is not None for m in mods.values()), tag
        assert torch.allclose(uncached, want, atol=1e-4) and torch.allclose(cached, want, atol=1e-4), tag


def test_cache_invalidation(teacher, calib):
    student = copy.deepcopy(teacher)
    E2.build_student(student, calib, L.ArmConfig("t", method="rtn", spec=L.QSpec(2, G), rotate="none"), CPU, log=QUIET)
    params = E2.trainable_parameters(student)
    x = calib[:1]
    E2.set_weight_cache(student, True)
    before = logits(student, x)
    opt = torch.optim.SGD(params, lr=10.0)
    rolls = [{"ids": calib[0, :40], "prompt_len": 8}]
    info = E2.train_step(student, teacher, params, opt, rolls, "dkl", 1.0)
    assert not info["skipped"]
    assert all(m._cache is None for m in linears(student).values())
    E2.set_weight_cache(student, True)
    cached = logits(student, x)
    E2.set_weight_cache(student, False)
    assert torch.allclose(cached, logits(student, x), atol=1e-5) and not torch.allclose(cached, before, atol=1e-5)
    # a gradient-enabled forward drops a cache that is still on
    E2.set_weight_cache(student, True)
    logits(student, x)
    student(x, use_cache=False)
    assert all(m._cache is None for m in linears(student).values())


def start_from_checkpoint(model_dir, state_dir):
    """The (quant, rest) entries that s1_run.s0() puts in pack.pt."""
    state = S.read_state(state_dir)
    quant = S.start_codes(state, G)
    rest = {k: v for k, v in state.items() if S.QKEY not in k and k[:-len(".weight")] not in quant}
    return quant, rest


def load(model_dir, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, attn_implementation="sdpa").eval()


def test_from_codes(model_dir, start_dir, teacher, calib):
    quant, rest = start_from_checkpoint(model_dir, start_dir)
    rest = dict(rest)
    rest["model.norm.weight"] = rest["model.norm.weight"] * 1.25          # must be taken from the checkpoint
    for dtype in (torch.float32, torch.float16):
        ref, student = load(model_dir, dtype), load(model_dir, dtype)
        S.set_weights(ref, quant, rest, G)                                # what S1 evaluates
        E2.build_student_from_codes(student, quant, rest, G, CPU)
        for n, m in linears(student).items():
            assert m.rin is None and m.rout is None
            assert torch.equal(m.dense_weight().to(dtype), ref.get_submodule(n).weight), (dtype, n)
        assert torch.equal(student.model.norm.weight, ref.model.norm.weight)
        x = calib[:1]
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        assert torch.allclose(logits(student, x).float(), logits(ref, x).float(), atol=tol), dtype
    # fp16 (the T4 dtype): one update goes through and keeps the trained tensors in fp32
    before = logits(student, calib[:1])
    params = E2.trainable_parameters(student)
    E2.trainable_parameters(student)                                  # calling twice is harmless
    assert all(p.dtype == torch.float32 for p in params)
    after = logits(student, calib[:1])
    assert after.dtype == torch.float16 and torch.allclose(after.float(), before.float(), atol=2e-2)
    opt = torch.optim.AdamW(params, lr=1e-3)
    fp16_teacher = load(model_dir, torch.float16)
    E2.set_checkpointing(student, True)
    info = E2.train_step(student, fp16_teacher, params, opt, [{"ids": calib[0, :40], "prompt_len": 8}], "dkl", 2.0 ** 12)
    E2.set_checkpointing(student, False)
    assert not info["skipped"] and info["grad_norm"] > 0, info


def test_loss_decreases(model_dir, start_dir, teacher, calib):
    quant, rest = start_from_checkpoint(model_dir, start_dir)
    student = load(model_dir)
    E2.build_student_from_codes(student, quant, rest, G, CPU)
    params = E2.trainable_parameters(student)
    frozen = {n: b.clone() for n, b in student.named_buffers() if n.endswith(("codes", "scale0"))}
    rolls = [{"ids": calib[i, :64], "prompt_len": 8} for i in range(4)]

    def loss():
        parts = [E2.sequence_loss(student, teacher, r["ids"], r["prompt_len"], "dkl", backward=False) for r in rolls]
        return sum(p[0] for p in parts) / sum(p[1] for p in parts)

    before = loss()
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    E2.set_checkpointing(student, True)
    for _ in range(30):
        E2.train_step(student, teacher, params, opt, rolls, "dkl", 1.0)
    E2.set_checkpointing(student, False)
    after = loss()
    print(f"  toy loss {before:.4f} -> {after:.4f}")
    assert after < 0.8 * before, (before, after)
    for n, b in student.named_buffers():
        assert n not in frozen or torch.equal(b, frozen[n]), n
    for m in linears(student).values():
        assert torch.equal(m.scales(), m.scale0 * torch.exp(m.theta))


def test_resume(tmp, model_dir, start_dir, teacher, tok):
    quant, rest = start_from_checkpoint(model_dir, start_dir)
    prompts = [L.build_prompt(tok, f"Compute {i}*3.") for i in range(20)]
    cfg = dict(rounds=3, buffer=6, updates=3, lr_theta=1e-2, lr_norm=1e-3, gen_batch=4, temperature=0.8,
               max_new_schedule=((0, 16), (2, 24)))

    def run(path, **over):
        student = load(model_dir)
        E2.build_student_from_codes(student, quant, rest, G, CPU)
        hist = E2.train(student, teacher, tok, prompts, path, {**cfg, **over}, log=QUIET)
        return E2.state_to_save(student), hist, student

    full, part = os.path.join(tmp, "full.pt"), os.path.join(tmp, "part.pt")
    a, ha, _ = run(full)
    _, h1, _ = run(part, rounds=1)
    assert len(h1) == 1
    b, hb, student = run(part)
    assert [h["updates"] for h in ha] == [3, 3, 3] and [h["max_new"] for h in ha] == [16, 16, 24], ha
    assert set(a) == set(b) and any(k.endswith("theta") for k in a) and any(k.endswith("norm.weight") for k in a)
    for k in a:
        assert a[k].dtype == torch.float32 and torch.equal(a[k], b[k]), k
    for x, y in zip(ha, hb):
        assert {k: v for k, v in x.items() if not k.endswith("seconds")} == {k: v for k, v in y.items()
                                                                     if not k.endswith("seconds")}
    sa, sb = (torch.load(p)["opt"]["state"] for p in (full, part))
    assert len(sa) == len(a)
    for i in sa:
        for k in sa[i]:
            assert torch.equal(sa[i][k], sb[i][k]), (i, k)
    assert all(m._cache is None for m in linears(student).values())
    try:
        run(part, lr_theta=1e-3)
    except AssertionError as e:
        assert "other settings" in str(e)
    else:
        raise AssertionError("resumed under another theta learning rate")
    # the time budget stops the loop and still leaves a checkpoint
    _, h, _ = run(os.path.join(tmp, "timed.pt"), hours=0.0)
    assert len(h) <= 1


def test_eos_is_kept(teacher, tok):
    """A response that ended with EOS keeps it, so the position that chose to stop is in the loss."""
    cfg = dict(E2.CFG, temperature=0.0, gen_batch=2)
    prompts = [L.build_prompt(tok, "a")]
    student = copy.deepcopy(teacher)
    first = E2.rollout(student, tok, prompts, 4, cfg, 0, set())[0]
    assert first["finish_reason"] == "length" and first["ids"].numel() == first["prompt_len"] + 4
    stop = int(first["ids"][first["prompt_len"] + 1])
    got = E2.rollout(student, tok, prompts, 4, cfg, 0, {stop})[0]
    assert got["finish_reason"] == "stop" and int(got["ids"][-1]) == tok.eos_token_id


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        md, sd, od = (os.path.join(tmp, n) for n in ("tiny", "start", "onq"))
        fakes.make_model(md)
        make_checkpoints(md, sd, od)
        tok = AutoTokenizer.from_pretrained(md)
        teacher = load(md)
        calib = torch.randint(0, teacher.config.vocab_size, (4, 64), generator=torch.Generator().manual_seed(0))
        test_quantizer_match(teacher, calib); print("ok dense weights = quantizer output")
        test_cache_invalidation(teacher, calib); print("ok cache invalidation")
        test_from_codes(md, sd, teacher, calib); print("ok start from (codes, scale, zero)")
        test_loss_decreases(md, sd, teacher, calib); print("ok loss decreases")
        test_resume(tmp, md, sd, teacher, tok); print("ok resume = uninterrupted")
        test_eos_is_kept(teacher, tok); print("ok eos kept")
    print("all tests passed")
