"""CPU tests for S0/S1: checkpoint reading, code recovery, closed-form refit, one full run."""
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

G = 32


def grid(W):
    w = W.reshape(W.shape[0], -1, G)
    lo, hi = w.amin(-1).clamp(max=0), w.amax(-1).clamp(min=0)
    s = (hi - lo) / 3
    z = (-lo / s).round()
    return s, z


def make_checkpoints(model_dir, start_dir, onq_dir):
    """start: FP32 weights + scales + zeros. onq: dense weights with known new codes and scales."""
    state = load_file(os.path.join(model_dir, "model.safetensors"))
    names = [k[:-7] for k in state if k.endswith("_proj.weight")]
    start, onq, truth = dict(state), dict(state), {}
    gen = torch.Generator().manual_seed(1)
    for n in names:
        W = state[n + ".weight"]
        s, z = grid(W)
        start[n + ".weight_quantizer.scale"] = s.reshape(-1, 1).contiguous()
        start[n + ".weight_quantizer.zero_point"] = z.reshape(-1, 1).contiguous()
        codes = torch.clamp(torch.round(W.reshape(W.shape[0], -1, G) / s[..., None]) + z[..., None], 0, 3)
        flip = torch.rand(codes.shape, generator=gen) < 0.1
        codes = torch.where(flip, (codes + 1) % 4, codes)
        s2 = s * (1 + 0.1 * (torch.rand(s.shape, generator=gen) - 0.5))
        dense = ((codes - z[..., None]) * s2[..., None]).reshape(W.shape)
        onq[n + ".weight"] = dense.to(torch.bfloat16).contiguous()
        truth[n] = (codes.reshape(W.shape).to(torch.uint8), s2)
    for d, st in ((start_dir, start), (onq_dir, onq)):
        os.makedirs(d, exist_ok=True)
        save_file(st, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    return names, truth


def test_recovery(start_dir, onq_dir, truth):
    start = S.start_codes(S.read_state(start_dir), G)
    onq = S.read_state(onq_dir)
    assert set(start) == set(truth)
    for n, (c, s, z) in start.items():
        W = onq[n + ".weight"].float()
        co, so, zo, ok = S.recover_codes(W, z, s, G)
        assert ok.float().mean() > 0.99, (n, ok.float().mean())
        rec = S.dequant(co, so, zo, G)
        assert (rec - W).abs().max() < 0.02 * s.max(), (n, float((rec - W).abs().max()))
        assert (co == truth[n][0]).float().mean() > 0.97, (n, float((co == truth[n][0]).float().mean()))
        assert ((so / truth[n][1] - 1).abs() < 0.02).float().mean() > 0.97, n


def test_refit_lowers_output_error(model_dir, start_dir):
    from transformers import AutoModelForCausalLM
    import e1_lib as L
    model = AutoModelForCausalLM.from_pretrained(model_dir, attn_implementation="sdpa").eval()
    start = S.start_codes(S.read_state(start_dir), G)
    calib = torch.randint(0, model.config.vocab_size, (4, 64))
    fit = S.refit_scales(model, start, calib, torch.device("cpu"), G, 1e-6)
    # the first layer's first linear sees the same inputs in both cases, so compare it directly
    name = "model.layers.0.self_attn.q_proj"
    inps, _ = L.capture_layer0_inputs(model, calib, torch.device("cpu"))
    x = model.model.layers[0].input_layernorm(inps).reshape(-1, inps.shape[-1])
    W = dict(model.named_parameters())[name + ".weight"].detach()
    err = lambda q: float(((x @ (S.dequant(*q, G) - W).T) ** 2).sum().detach())
    assert err(fit[name]) <= err(start[name]) * 1.0001, (err(fit[name]), err(start[name]))


def test_end_to_end(tmp, model_dir, start_dir, onq_dir):
    cfg = dict(model_id=model_dir, start_id=start_dir, onq_id=onq_dir, test=True, group_size=G, math_n=6, swap_n=4,
               math_max_tokens=40, forced_max_tokens=8, batch_size=4, calib_n=4, calib_seqlen=64, refit_n=4,
               out_dir="e1_results", stage="s1")
    json.dump(cfg, open(os.path.join(tmp, "e1_params.json"), "w"))
    script = os.path.join(HERE, "run_s1_with_fakes.py")
    p = subprocess.run([sys.executable, script], cwd=tmp, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    out = os.path.join(tmp, "e1_results")
    n = len(json.load(open(os.path.join(out, "data", "eval.json"))))
    for a in S.ARMS:
        r = json.load(open(os.path.join(out, a + ".json")))
        assert r["math"]["n"] == (4 if a.startswith("A_swap") else n), (a, r["math"]["n"], n)
    s0 = json.load(open(os.path.join(out, "s0_report.json")))
    assert s0["onq_groups_on_grid"] > 0.99 and 0.8 < s0["codes_unchanged"] < 0.97, s0
    assert s0["zero_unchanged"] > 0.97 and not s0["missing_in_onq"], s0
    d = json.load(open(os.path.join(out, "decision.json")))
    for k in ("validity", "rotation", "refit_minus_start", "A_swap_scales", "A_swap_codes", "forced_answer_accuracy"):
        assert k in d, (k, d)
    again = subprocess.run([sys.executable, script], cwd=tmp, capture_output=True, text=True, timeout=900)
    assert again.returncode == 0 and " start A_" not in again.stdout, again.stdout[-2000:]


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        md, sd, od = (os.path.join(tmp, n) for n in ("tiny", "start", "onq"))
        fakes.make_model(md)
        names, truth = make_checkpoints(md, sd, od)
        test_recovery(sd, od, truth); print("ok code recovery")
        test_refit_lowers_output_error(md, sd); print("ok closed-form refit")
        test_end_to_end(tmp, md, sd, od); print("ok end to end + resume")
    print("all tests passed")
