"""CPU tests of the real torch code for E1. No GPU, no network.
Run:  python3 scripts/tests/test_e1_cpu.py      (needs torch, transformers, datasets)
They check plumbing and math, not anything about reasoning quality.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import e1_lib as L  # noqa: E402
import e1_run as R  # noqa: E402


def test_gptq_matches_numpy_reference():
    src = open(os.path.join(HERE, "check_e1_math_numpy.py")).read().split("rows, cols, g = ")[0]
    ref = {}
    exec(src, ref)
    rng = np.random.default_rng(3)
    X = rng.standard_normal((2048, 128)) @ (np.eye(128) + 0.3 * rng.standard_normal((128, 128)))
    H, W = X.T @ X / 2048, rng.standard_normal((48, 128)) * 0.02
    for act in (False, True):
        a = ref["gptq"](W.copy(), H.copy(), 2, 32, act_order=act, block=32)
        b, _ = L.gptq_quantize(torch.tensor(W).float(), torch.tensor(H).float(), L.QSpec(2, 32),
                               act_order=act, block=32)
        err = np.abs(a - b.numpy()).max() / np.abs(a).max()
        # fp32 vs fp64 can flip a rare rounding tie, so compare the objective, then most entries
        obj = lambda Q: np.trace((W - Q) @ H @ (W - Q).T)
        assert abs(obj(a) - obj(b.numpy())) / obj(a) < 0.02, (act, err)
        assert np.mean(np.abs(a - b.numpy()) < 1e-4) > 0.97, (act, err)


def test_rotation_is_orthogonal():
    W, rin = torch.randn(10, 96), L.RHT.make(96, 512, 7, "cpu")
    assert rin.block == 32
    assert torch.allclose(rin.right_T(rin.right(W)), W, atol=1e-5)
    assert torch.allclose(rin.right(W).norm(), W.norm(), rtol=1e-5)


def test_continuous_batching_equals_single_greedy(model, tok):
    prompts = [L.build_prompt(tok, "x" * (3 + 7 * i % 23) + str(i)) for i in range(11)]
    reqs = [dict(key=i, prompt=p, max_new=5 + (i * 13) % 40) for i, p in enumerate(prompts)]
    got = {}
    n = L.generate_continuous(model, tok, reqs, 0.0, 1.0, 4, 0, lambda r: got.__setitem__(r["key"], r))
    assert n == len(reqs) and len(got) == len(reqs)
    for r in reqs:
        ids = tok(r["prompt"], add_special_tokens=False, return_tensors="pt").input_ids
        with torch.no_grad():
            ref = model.generate(ids, do_sample=False, max_new_tokens=r["max_new"], pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
        if tok.eos_token_id in ref:
            ref = ref[:ref.index(tok.eos_token_id)]
        assert got[r["key"]]["token_ids"] == ref, (r["key"], got[r["key"]]["token_ids"], ref)


def test_sampler_top_p():
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.06, 0.04]])).repeat(4000, 1)
    g = torch.Generator().manual_seed(0)
    t = L.sample_logits(logits, 1.0, 0.85, g)
    assert set(t.tolist()) == {0, 1}
    assert abs((t == 0).float().mean().item() - 2 / 3) < 0.03


def test_scoring():
    for pred, gold in [("\\frac{1}{2}", "0.5"), ("x^2+1", "1+x^2"), ("2\\sqrt{3}", "\\sqrt{12}"), ("1000", "1,000"),
                       ("(3, \\frac{\\pi}{2})", "\\left(3,\\frac{\\pi}{2}\\right)")]:
        assert L.answers_match(pred, gold), (pred, gold)
    assert not L.answers_match("3", "4") and not L.answers_match(None, "4")
    s = L.score_generation("a </think> so \\boxed{\\frac{1}{2}}", [1, 2], "stop", "\\frac12")
    assert s["correct"] and s["terminated"] and not s["truncated"]
    s = L.score_generation("\\boxed{3}", [1, 2], "loop_stop", "3")
    assert s["truncated"] and not s["terminated"]
    assert L.is_hard_loop(list(range(30)) * 40) and not L.is_hard_loop(list(range(2000)))


def run(args, cwd):
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_with_fakes.py"), *args], cwd=cwd,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


def test_review_fixes(tok, tmp):
    sc = L.score_generation("<think>\nmaybe \\boxed{7}", [1], "length", "7")
    assert not sc["correct"] and sc["correct_lenient"], sc          # a guess inside thinking does not count
    for text in ("so \\boxed{5}", "Answer: $\\boxed{5}$"):
        ids = tok(text, add_special_tokens=False).input_ids
        q = L.boxed_positions(tok, ids)
        assert len(q) == 1 and tok.decode(ids[q[0]:]).lstrip().startswith("\\boxed"), (text, q)

    folder = os.path.join(tmp, "earlier")
    os.makedirs(os.path.join(folder, "data"))
    for name in ("A0_fp16.json", "A0_fp16_layers.json", "e1b_pins.json", "decision.json", "data/eval.json",
                 "data/diag.json"):
        open(os.path.join(folder, name), "w").write("{}")
    open(os.path.join(folder, "A2_generations.jsonl"), "w").write('{"unique_id": 1, "text": "long"}\n{"half')
    sys.path.insert(0, os.path.dirname(HERE))
    import kaggle_bundle
    got = kaggle_bundle.resume_files(folder)
    want = {"A0_fp16.json", "e1b_pins.json", "data/eval.json", "data/diag.json", "A2_generations.jsonl"}
    assert {os.path.relpath(k, "e1_results") for k in got} == want, sorted(got)
    assert "text" not in got[os.path.join("e1_results", "A2_generations.jsonl")]

    cfg = dict(out_dir=folder, fingerprint="abc", math_n=1)
    json.dump({"fingerprint": "old"}, open(os.path.join(folder, "A0_fp16.json"), "w"))
    assert not R.done(cfg, "A0_fp16")                                # stale result is redone
    json.dump({"fingerprint": "abc"}, open(os.path.join(folder, "A0_fp16.json"), "w"))
    assert R.done(cfg, "A0_fp16")
    me = [os.path.abspath(__file__)]
    assert R.fingerprint(cfg, me) == R.fingerprint(dict(cfg, batch_size=3, arms=["x"]), me)
    assert R.fingerprint(cfg, me) != R.fingerprint(dict(cfg, math_n=2), me)


def test_end_to_end(tmp, model_dir):
    small = dict(model_id=model_dir, test=True, calib_n=4, calib_seqlen=64, group_size=32, math_n=10,
                 math_samples=2, math_max_tokens=48, gsm8k_n=6, gsm8k_max_tokens=32, batch_size=5, ppl_windows=2,
                 n_diag_traces=3, diag_max_len=160, n_sens_traces=2, sens_max_len=128)
    core_arms = ["A0_fp16", "A2_gptq_int2", "A3_had_gptq_int2"]
    p = os.path.join(tmp, "e1_params.json")
    json.dump(dict(small, stage="smoke", math_n=4, math_samples=1, gsm8k_n=0, out_dir="smoke_results"), open(p, "w"))
    run([], tmp)
    assert "projected_core_gpu_hours" in json.load(open(os.path.join(tmp, "smoke_results", "decision.json")))
    for stage in ("core", "extra", "e1b"):
        json.dump(dict(small, stage=stage), open(p, "w"))
        run([], tmp)
    out = os.path.join(tmp, "e1_results")
    for a in core_arms + ["A1_rtn_int2", "A4_had_lloydmax2", "A5_gptq_int3", "A3_had_gptq_int2@seed1",
                          "A2_gptq_int2@noact", "A3_had_gptq_int2@noact",
                          "E1b_pin_term", "E1b_pin_all"]:
        r = json.load(open(os.path.join(out, a + ".json")))
        assert r["math"]["n"] == 20 and r["gsm8k"]["n"] == 6, (a, r["math"]["n"])
    fp, rtn = (json.load(open(os.path.join(out, a + ".json"))) for a in ("A0_fp16", "A1_rtn_int2"))
    assert fp["kl_all"] < 1e-3 < rtn["kl_all"], (fp["kl_all"], rtn["kl_all"])
    d = json.load(open(os.path.join(out, "decision.json")))
    assert "E1b" in d and d["sanity_fp16_ok"] is False      # random model: the gate must refuse
    assert d["GO_H1"] is None and d["KILL_ptq_init"] is None

    # resume: drop one result and most of its generations; only the missing sequences are redone
    gens = os.path.join(out, "A2_gptq_int2_generations.jsonl")
    lines = open(gens).read().splitlines(True)
    open(gens, "w").write("".join(lines[:9]) + '{"half')
    os.remove(os.path.join(out, "A2_gptq_int2.json"))
    json.dump(dict(small, stage="core"), open(p, "w"))
    log = run([], tmp)
    assert "start A2_gptq_int2" in log and "start A0_fp16" not in log
    assert json.load(open(os.path.join(out, "A2_gptq_int2.json")))["math"]["n"] == 20


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        md = os.path.join(tmp, "tiny")
        fakes.make_model(md)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(md)
        model = AutoModelForCausalLM.from_pretrained(md, attn_implementation="sdpa").eval()
        test_gptq_matches_numpy_reference(); print("ok gptq vs numpy")
        test_rotation_is_orthogonal(); print("ok rotation")
        test_sampler_top_p(); print("ok top-p")
        test_scoring(); print("ok scoring")
        test_continuous_batching_equals_single_greedy(model, tok); print("ok continuous batching")
        test_review_fixes(tok, tmp); print("ok review fixes")
        test_end_to_end(tmp, md); print("ok end to end + resume")
    print("all tests passed")
