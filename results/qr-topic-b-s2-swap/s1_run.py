"""S0 + S1 of the staged E2 plan: no training. Qwen3-1.7B at W2 (2-bit, group 128).

  python s1_run.py                   S0 (parameter comparison), then the S1 arms, one per GPU
  python s1_run.py --worker ARM      (internal) build one variant, evaluate, save

S0 compares a public calibrated W2 checkpoint ("start": FP32 weights, scales, zero points)
with the public OnQ release ("onq": dense fake-quant weights), recovering OnQ's codes and
scales group by group. S1 evaluates on a fixed MATH-500 subset:

  A_fp16          full-precision teacher
  A_start         calibrated start (also scored with a forced answer for unfinished traces)
  A_onq           OnQ release
  A_swap_scales   start codes + OnQ scales and RMSNorm gains   (first swap_n problems)
  A_swap_codes    OnQ codes + start scales and RMSNorm gains   (first swap_n problems)
  A_rot_gptq      Hadamard + GPTQ on the FP16 model
  A_refit         start codes, scales refitted in closed form to the FP layer outputs

Gates are in topic/reviews/method_redteam_and_e2_plan.md, section 2.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import torch

import e1_lib as L
import e1_run as E

CFG = dict(
    model_id="Qwen/Qwen3-1.7B",
    start_id="BoyuannnZ/w2_1.7",
    onq_id="BoyuannnZ/OnQ-Qwen3-1.7B-W2",
    out_dir="e1_results",             # the Kaggle bundle restores finished results from here
    seed=0, group_size=128, max_hadamard_block=512,
    math_n=200, swap_n=100, math_max_tokens=8192, forced_max_tokens=64,
    temperature=0.6, top_p=0.95, batch_size=16, loop_stop=True,
    calib_source="openr1", calib_n=128, calib_seqlen=2048, refit_n=32, refit_damp=1e-4,
    delete_start_cache=True, budget_hours=10.0,
)
ARMS = ["A_fp16", "A_start", "A_onq", "A_rot_gptq", "A_refit", "A_swap_scales", "A_swap_codes"]
QKEY = ".weight_quantizer."


def load_cfg(params="e1_params.json") -> dict:
    over = json.load(open(params)) if os.path.exists(params) else {}
    over.pop("stage", None)
    cfg = {**CFG, **over}
    os.makedirs(os.path.join(cfg["out_dir"], "data"), exist_ok=True)
    return cfg


def data(cfg, name):
    return E.path(cfg, "data", name)


# ----------------------------------------------------------------------------
# Checkpoint reading and the (codes, scale, zero) representation
# ----------------------------------------------------------------------------

def checkpoint_dir(repo: str) -> str:
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])


def read_state(d: str) -> dict:
    from safetensors.torch import load_file
    state = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        state.update(load_file(f))
    assert state, f"no safetensors in {d}"
    return state


def start_codes(state: dict, group: int) -> dict:
    """{linear: (codes uint8 (out, in), scale (out, n_groups), zero (out, n_groups))}"""
    out = {}
    for key in list(state):
        if not key.endswith(QKEY + "scale"):
            continue
        name = key[:-len(QKEY + "scale")]
        W = state[name + ".weight"].float()
        n_out, n_in = W.shape
        assert n_in % group == 0, (name, W.shape)
        s = state[key].float()
        z = state[name + QKEY + "zero_point"].float()
        assert s.numel() == z.numel() == n_out * n_in // group, (name, tuple(W.shape), tuple(s.shape))
        s = s.reshape(n_out, n_in // group)
        z = z.reshape(n_out, n_in // group).round()
        q = torch.clamp(torch.round(W.reshape(n_out, -1, group) / s.unsqueeze(-1)) + z.unsqueeze(-1), 0, 3)
        out[name] = (q.reshape(n_out, n_in).to(torch.uint8), s, z.to(torch.uint8))
    assert out, "no quantizer tensors found"
    return out


def dequant(codes, scale, zero, group: int) -> torch.Tensor:
    n_out, n_in = codes.shape
    q = codes.reshape(n_out, -1, group).float() - zero.float().unsqueeze(-1)
    return (q * scale.unsqueeze(-1)).reshape(n_out, n_in)


def recover_codes(W: torch.Tensor, zero: torch.Tensor, start_scale: torch.Tensor, group: int, tol: float = 0.02):
    """Recover (codes, scale, zero, ok) from a dense fake-quantized weight.

    Inside a group every value is (k - z) * s with k in 0..3. With z taken from the start
    checkpoint, s is one of |w|max/1..3 on either side; among the candidates that put every
    value on the grid, take the one closest to the start scale. Groups that do not fit
    are retried with the other three zero points. `ok` marks groups that fit.
    """
    n_out, n_in = W.shape
    w = W.float().reshape(n_out, -1, group)
    best_s = start_scale.float().abs().clone()
    best_z = zero.float().clone()
    ok = torch.zeros_like(best_s, dtype=torch.bool)
    pos = w.amax(-1).clamp(min=0)
    neg = (-w.amin(-1)).clamp(min=0)
    ref = start_scale.float().abs().clamp(min=1e-12).log()
    zeros = [zero.float()] + [torch.full_like(best_z, float(k)) for k in range(4)]
    for z in zeros:
        dist = torch.full_like(best_s, float("inf"))
        cand_s = best_s.clone()
        for mag in (pos, neg):
            for m in (1, 2, 3):
                s = mag / m
                t = w / s.clamp(min=1e-30).unsqueeze(-1) + z.unsqueeze(-1)
                fit = (s > 0) & ((t - t.round()).abs().amax(-1) < tol) & (t.amin(-1) > -0.5) & (t.amax(-1) < 3.5)
                d = (s.clamp(min=1e-30).log() - ref).abs()
                take = fit & (d < dist)
                dist = torch.where(take, d, dist)
                cand_s = torch.where(take, s, cand_s)
        new = ~ok & torch.isfinite(dist)
        best_s = torch.where(new, cand_s, best_s)
        best_z = torch.where(new, z, best_z)
        ok |= new
    ok |= (pos == 0) & (neg == 0)                       # an all-zero group fits any scale
    t = w / best_s.clamp(min=1e-30).unsqueeze(-1) + best_z.unsqueeze(-1)
    codes = t.round().clamp(0, 3).reshape(n_out, n_in).to(torch.uint8)
    return codes, best_s, best_z.to(torch.uint8), ok


# ----------------------------------------------------------------------------
# S0
# ----------------------------------------------------------------------------

def s0(cfg):
    """Pack both checkpoints as (codes, scale, zero) + the other tensors, and compare them."""
    g = cfg["group_size"]
    start_dir = checkpoint_dir(cfg["start_id"])
    state = read_state(start_dir)
    start = start_codes(state, g)
    rest = {k: v.clone() for k, v in state.items() if QKEY not in k and k[:-len(".weight")] not in start}
    del state
    gc.collect()
    onq_state = read_state(checkpoint_dir(cfg["onq_id"]))
    onq, rows = {}, []
    tot = dict(groups=0, fit=0, weights=0, code_same=0, zero_same=0)
    num_res, num_den, ratios = 0.0, 0.0, []
    for name, (c, s, z) in start.items():
        W = onq_state[name + ".weight"].float()
        co, so, zo, ok = recover_codes(W, z, s, g)
        onq[name] = (co, so, zo)
        # how much of the weight change is plain rescaling of the start codes?
        a, b = dequant(c, s, z, g).reshape(W.shape[0], -1, g), W.reshape(W.shape[0], -1, g)
        fit = (a * b).sum(-1) / (a * a).sum(-1).clamp(min=1e-30)
        num_den += float(((b - a) ** 2).sum())
        num_res += float(((b - fit.unsqueeze(-1) * a) ** 2).sum())
        rel = (so / s.abs().clamp(min=1e-30) - 1).abs()[ok]
        ratios.append(rel)
        row = dict(name=name, fit_frac=float(ok.float().mean()), code_same=float((co == c).float().mean()),
                   zero_same=float((zo == z).float().mean()), median_rel_scale=float(rel.median()) if rel.numel() else None)
        rows.append(row)
        tot["groups"] += ok.numel(); tot["fit"] += int(ok.sum()); tot["weights"] += c.numel()
        tot["code_same"] += int((co == c).sum()); tot["zero_same"] += int((zo == z).sum())
    onq_rest = {k: onq_state[k].clone() for k in rest if k in onq_state}
    del onq_state
    gc.collect()
    n_other = sum(v.numel() for v in rest.values())
    report = dict(
        linears=len(start), group_size=g, groups=tot["groups"], quantized_weights=tot["weights"],
        onq_groups_on_grid=tot["fit"] / tot["groups"],
        codes_unchanged=tot["code_same"] / tot["weights"],
        zero_unchanged=tot["zero_same"] / tot["groups"],
        median_rel_scale_change=float(torch.cat(ratios).median()),
        weight_change_explained_by_rescaling=1 - num_res / max(num_den, 1e-30),
        bytes_quantized_part=tot["weights"] / 4 + tot["groups"] * 2.25,   # 2 bits + fp16 scale + 2-bit zero
        bytes_other_fp16=n_other * 2,
        missing_in_onq=sorted(set(rest) - set(onq_rest)),
        layers=rows,
    )
    L.save_json(report, E.path(cfg, "s0_report.json"))
    print({k: v for k, v in report.items() if k != "layers"}, flush=True)
    torch.save(dict(start=start, onq=onq, rest=rest, onq_rest=onq_rest), data(cfg, "pack.pt"))
    if cfg["delete_start_cache"] and not os.path.isdir(cfg["start_id"]):
        shutil.rmtree(os.path.dirname(os.path.dirname(start_dir)), ignore_errors=True)   # ~8 GB of FP32


def prepare(cfg):
    if not os.path.exists(data(cfg, "pack.pt")):
        s0(cfg)
    ev, cal = data(cfg, "eval.json"), data(cfg, "calib.pt")
    if os.path.exists(ev) and os.path.exists(cal):
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    rows = [dict(task="math", uid=r["unique_id"], prompt=L.build_prompt(tok, r["problem"]), gold=r["answer"],
                 max_new=cfg["math_max_tokens"], n=1)
            for r in L.load_math500_subset(cfg["math_n"], cfg["seed"])]
    L.save_json(rows, ev)
    torch.save(L.load_calibration(tok, cfg["calib_source"], cfg["calib_n"], cfg["calib_seqlen"], cfg["seed"]), cal)


# ----------------------------------------------------------------------------
# Variants
# ----------------------------------------------------------------------------

@torch.no_grad()
def set_weights(model, quant: dict, rest: dict, group: int):
    params = dict(model.named_parameters())
    for k, v in rest.items():
        if k in params:                          # norms, embeddings, lm_head if present
            params[k].copy_(v.to(params[k].device))
    for name, (c, s, z) in quant.items():
        params[name + ".weight"].copy_(dequant(c, s, z, group).to(params[name + ".weight"].device))


@torch.no_grad()
def refit_scales(model, quant: dict, calib: torch.Tensor, device, group: int, damp: float) -> dict:
    """Per output row, the group scales minimising ||(W_fp - s * (codes - zero)) x|| on FP inputs."""
    layers = L._get_layers(model)
    inps, kwargs = L.capture_layer0_inputs(model, calib, device)
    out = {}
    for li, layer in enumerate(layers):
        mods = {n: layer.get_submodule(n) for n in L.LINEAR_NAMES}
        Hs, handles = {}, []

        def make_hook(n):
            def hook(mod, inp, _):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                Hs[n] = Hs.get(n, 0) + x.t() @ x
            return hook

        for n, m in mods.items():
            handles.append(m.register_forward_hook(make_hook(n)))
        inps = torch.cat([L._layer_forward(layer, inps[i:i + 1], kwargs) for i in range(inps.shape[0])], 0)
        for h in handles:
            h.remove()
        for n, m in mods.items():
            full = f"model.layers.{li}.{n}"
            c, s, z = quant[full]
            H = Hs[n]
            n_out, n_in = c.shape
            G = n_in // group
            cc = (c.reshape(n_out, G, group).float() - z.float().unsqueeze(-1)).to(device)
            Hr = H.reshape(G, group, G, group)
            A = torch.empty(n_out, G, G, device=device)
            for gi in range(G):
                t = torch.einsum("ok,khl->ohl", cc[:, gi], Hr[gi])
                A[:, gi] = (t * cc).sum(-1)
            b = ((m.weight.float() @ H).reshape(n_out, G, group) * cc).sum(-1)
            diag = A.diagonal(dim1=1, dim2=2)
            lam = damp * diag.mean(-1, keepdim=True).clamp(min=1e-12)
            A = A.double() + torch.diag_embed(lam.expand(-1, G).double())
            rhs = b.double() + lam.double() * s.to(device).double()
            new = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1).float().cpu()
            assert torch.isfinite(new).all(), full
            out[full] = (c, new, z)
    return out


def build(cfg, name, model, dev):
    """Turn the FP model into the named variant in place."""
    if name == "A_fp16":
        return {}
    if name == "A_rot_gptq":
        calib = torch.load(data(cfg, "calib.pt"))
        st = L.quantize_model(model, calib, E.make_arm(cfg, "A3_had_gptq_int2"), dev)
        return {k: v for k, v in st.items() if k != "layers"}
    g = cfg["group_size"]
    pack = torch.load(data(cfg, "pack.pt"))
    start, onq = pack["start"], pack["onq"]
    info = {}
    if name == "A_refit":
        calib = torch.load(data(cfg, "calib.pt"))[:cfg["refit_n"]]
        quant = refit_scales(model, start, calib, dev, g, cfg["refit_damp"])   # needs FP weights: before loading
        rest = pack["rest"]
    elif name == "A_start":
        quant, rest = start, pack["rest"]
        num = den = 0.0
        params = dict(model.named_parameters())
        for n, (c, s, z) in start.items():
            W = params[n + ".weight"].detach().float().cpu()
            num += float(((dequant(c, s, z, g) - W) ** 2).sum()); den += float((W ** 2).sum())
        info["rel_weight_error_vs_fp"] = num / den
        assert info["rel_weight_error_vs_fp"] < 0.8, f"start checkpoint looks mis-read: {info}"
    elif name == "A_onq":
        quant, rest = onq, pack["onq_rest"]
    elif name == "A_swap_scales":
        quant = {n: (start[n][0], onq[n][1], start[n][2]) for n in start}
        rest = pack["onq_rest"]
    elif name == "A_swap_codes":
        quant = {n: (onq[n][0], start[n][1], onq[n][2]) for n in start}
        rest = pack["rest"]
    else:
        raise ValueError(name)
    set_weights(model, quant, rest, g)
    return info


# ----------------------------------------------------------------------------
# One arm
# ----------------------------------------------------------------------------

def generate_into(cfg, model, tok, dev, reqs, path, golds, deadline, eos, need_text=False):
    """Generate the requests not yet in `path` (jsonl), appending as each one finishes."""
    fp = cfg.get("fingerprint")
    # a record restored from an earlier session has no text; redo it only if the text is needed
    have = {g["unique_id"] for g in E.read_jsonl(path)
            if g.get("fp") == fp and (not need_text or "text" in g or g["terminated"])}
    bs = cfg["batch_size"]
    with open(path, "a+") as f:
        if f.tell() > 0:
            with open(path, "rb") as h:
                h.seek(-1, os.SEEK_END)
                if h.read(1) != b"\n":
                    f.write("\n")

        def on_finish(o):
            uid = o["key"]
            gold, prefix = golds[uid]
            sc = L.score_generation(prefix + o["text"], o["token_ids"], o["finish_reason"], gold)
            f.write(json.dumps(dict(fp=fp, unique_id=uid, sample=0, finish_reason=o["finish_reason"], **sc,
                                    text=o["text"])) + "\n")
            f.flush()
            have.add(uid)

        while True:
            todo = [r for r in reqs if r["key"] not in have]
            if not todo or (deadline and time.time() > deadline):
                break
            try:
                L.generate_continuous(model, tok, todo, cfg["temperature"], cfg["top_p"], bs, cfg["seed"] + len(have),
                                      on_finish, eos_ids=eos, loop_stop=cfg["loop_stop"], deadline=deadline)
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                bs //= 2
                torch.cuda.empty_cache()
                print("out of memory: batch size ->", bs, flush=True)
    keys = {r["key"] for r in reqs}
    return list({g["unique_id"]: g for g in E.read_jsonl(path) if g.get("fp") == fp and g["unique_id"] in keys}
                .values())


def worker(cfg, name, deadline=None):
    res_path = E.path(cfg, f"{name}.json")
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    L.seed_all(cfg["seed"])
    model, tok, dev = E.load_model(cfg)
    info = build(cfg, name, model, dev)
    with torch.no_grad():
        probe = torch.tensor([tok("Compute 17 * 23. " * 20).input_ids], device=dev)
        if not torch.isfinite(model(probe, use_cache=False).logits).all():
            raise RuntimeError(f"{name}: non-finite logits (fp16 overflow?)")
    rows = json.load(open(data(cfg, "eval.json")))
    if name.startswith("A_swap"):
        rows = rows[:cfg["swap_n"]]
    eos = E.eos_ids(model, tok)
    reqs = [dict(key=r["uid"], prompt=r["prompt"], max_new=r["max_new"]) for r in rows]
    golds = {r["uid"]: (r["gold"], "") for r in rows}
    t0 = time.time()
    recs = generate_into(cfg, model, tok, dev, reqs, E.path(cfg, f"{name}_generations.jsonl"), golds, deadline, eos,
                         need_text=name == "A_start")
    if len(recs) < len(reqs):
        print(f"{name}: stopped at {len(recs)}/{len(reqs)} (time budget); not finalised")
        return
    out = dict(arm=name, fingerprint=cfg.get("fingerprint"), build=info, gen_seconds=time.time() - t0, gen_tokens=sum(r["n_tokens"] for r in recs),
               math=L.summarize(recs), per_problem_math=L.per_problem_acc(recs),
               protocol={k: cfg[k] for k in ("model_id", "start_id", "onq_id", "math_n", "swap_n", "math_max_tokens",
                                             "temperature", "top_p", "loop_stop", "seed")})

    if name == "A_start":                        # forced answer for traces that did not finish
        prompts = {r["uid"]: r["prompt"] for r in rows}
        open_ = [r for r in recs if not r["terminated"]]
        suffix = "\n</think>\n\nThe final answer is \\boxed{"
        freqs, fgold = [], {}
        for r in open_:
            body = r["text"].split("</think>")[0].rstrip()
            freqs.append(dict(key=r["unique_id"], prompt=prompts[r["unique_id"]] + body + suffix,
                              max_new=cfg["forced_max_tokens"]))
            fgold[r["unique_id"]] = (golds[r["unique_id"]][0], suffix)
        forced = generate_into(cfg, model, tok, dev, freqs, E.path(cfg, f"{name}_forced.jsonl"), fgold, deadline,
                               eos) if freqs else []
        if len(forced) < len(freqs):
            return
        got = {r["unique_id"]: r["correct"] for r in forced}
        acc = {r["unique_id"]: float(got.get(r["unique_id"], r["correct"])) for r in recs}
        out["forced"] = dict(n_forced=len(freqs), accuracy=sum(acc.values()) / len(acc), per_problem=acc)
    L.save_json(out, res_path)


# ----------------------------------------------------------------------------
# Gates
# ----------------------------------------------------------------------------

def analyse(cfg):
    res = {a: json.load(open(E.path(cfg, f"{a}.json"))) for a in ARMS if E.done(cfg, a)}
    if not res:
        print("no finished arms")
        return {}
    acc = {a: r["math"]["accuracy"] for a, r in res.items()}
    for a, r in res.items():
        print(a, {k: round(v, 3) for k, v in r["math"].items() if isinstance(v, float)})
    d = {"accuracy": acc}
    if "A_start" in res and "A_onq" in res:
        base, top = res["A_start"], res["A_onq"]
        gap = L.paired_bootstrap(base["per_problem_math"], top["per_problem_math"])
        d["onq_minus_start"] = gap
        g = gap["mean_diff"]
        d["validity"] = "ok" if g >= 0.30 else "use 500 problems in S2" if g >= 0.15 else "STOP: fix the harness"
        d["forced_answer_accuracy"] = base["forced"]["accuracy"]
        d["forced_closes_half_of_gap"] = g > 0 and (base["forced"]["accuracy"] - acc["A_start"]) >= 0.5 * g
        if "A_rot_gptq" in res:
            diff = L.paired_bootstrap(base["per_problem_math"], res["A_rot_gptq"]["per_problem_math"])
            d["rot_minus_start"] = diff
            v = diff["mean_diff"]
            d["rotation"] = "keep the claim for S3" if v >= -0.05 else "drop" if v < -0.15 else "secondary arm only"
        if "A_refit" in res:
            d["refit_minus_start"] = L.paired_bootstrap(base["per_problem_math"], res["A_refit"]["per_problem_math"])
        for a in ("A_swap_scales", "A_swap_codes"):
            if a in res:                          # paired over the problems the swap arm ran
                sub = set(res[a]["per_problem_math"])
                lo, hi, sw = (sum(x["per_problem_math"][k] for k in sub) / len(sub) for x in (base, top, res[a]))
                d[a] = dict(accuracy=sw, start=lo, onq=hi, share_of_gap=(sw - lo) / (hi - lo) if hi != lo else None)
    print(json.dumps(d, indent=1))
    L.save_json(d, E.path(cfg, "decision.json"))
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
        return prepare(cfg)
    deadline = time.time() + cfg["budget_hours"] * 3600
    cfg["fingerprint"] = E.fingerprint(cfg, [L.__file__, E.__file__, os.path.join(os.path.dirname(L.__file__),
                                                                                "s1_run.py")])
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env), E.path(cfg, "run_config_s1.json"))
    print(env)
    if not all(os.path.exists(data(cfg, n)) for n in ("pack.pt", "eval.json", "calib.pt")):
        L.save_json(cfg, data(cfg, "cfg.json"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--prepare", "--params", data(cfg, "cfg.json")],
                       check=True)
    failed = E.run_arms(cfg, list(ARMS), script=__file__, deadline=deadline)
    analyse(cfg)
    if failed:
        raise SystemExit(f"arms failed: {failed}")


if __name__ == "__main__":
    main()
