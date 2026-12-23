"""E2, arm FULL of the staged plan (topic/reviews/method_redteam_and_e2_plan.md, section 2):
all latent weights (straight-through estimator) + group scales + RMSNorm gains, with the loss,
prompts, round structure and token budget of the ON arm (e2_run.py), from the same start.

  python e2_full.py                  prepare, latent-LR sweep, train, evaluate, gates
  python e2_full.py --phase NAME     (internal) prepare | sweep | train
  python e2_full.py --worker ARM     (internal) evaluate FULL or FULL_half

It runs as its own Kaggle session and needs the finished ON run attached as input (teacher
traces, prompts, eval set, theta learning rate, token budget, ON results). S1's output gives
rho and the refit baseline.

Quantizer: q = clamp(round(latent / s) + z, 0, 3), w = s * (q - z), s = s0 * exp(theta), z fixed.
Latent gradients are LSQ's (arXiv 1902.08153) without its gradient scale, which Adam cancels: the
latent gets dL/dw where latent/s + z lies in [0, 3] and 0 outside. s gets dL/dw * (q - z), as in
the scales-only arm, so the two arms differ only in whether latents train (LSQ's s gradient,
dL/dw * (q - x) inside the range, is behind FullLinear.lsq_scale_grad and off).

Memory: latents (fp32) and their Adam moments (bf16) stay in CPU RAM and visit the GPU one
tensor at a time. The GPU holds what ON holds (int8 codes) plus, in training only, an int8
residual and the fp32 weight gradient.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import torch

import e1_lib as L
import e1_run as E
import e2_run as R
import e2_scale_opd as E2
import s1_run as S

CFG = dict(
    {k: S.CFG[k] for k in R.SHARED},
    out_dir="e2_full_results",
    pack_path="/tmp/e2_full_pack.pt",        # start codes (e2_run's format); rebuilt each session
    latent_path="/tmp/e2_full_latents.pt",   # fp32 start latents, 5.6 GB; rebuilt each session
    input_dir="/kaggle/input",
    require_resume=False,                    # fail instead of silently starting from zero
    budget_hours=11.0, margin_minutes=15, eval_reserve_hours=0.8,
    lrs_latent=[1e-6, 5e-6, 2e-5],           # swept on ON's teacher traces, theta LR fixed to ON's
    lr_latent=5e-6,                          # used only when lrs_latent is empty
    latent_eps=1e-12,                        # per-weight gradients are far below torch's default 1e-8
    state_dtype="bfloat16",                  # Adam moments of the latents
    save_every=5,                            # rounds between resume checkpoints (about 11 GB each)
    big_n=500,                               # as in e2_run
    keep_checkpoint=False,                   # delete the resume checkpoint once everything is evaluated
    half_n=100, probe_len=8192, gen_batch=16,
    delete_start_cache=True,
)
ARMS = ["FULL", "FULL_half"]
ON_ARMS = ["ON", "ON_meantheta", "ON_half"]
FREE = ("out_dir", "pack_path", "latent_path", "big_n", "input_dir", "require_resume", "budget_hours",
        "margin_minutes", "eval_reserve_hours", "save_every", "keep_checkpoint", "batch_size", "gen_batch",
        "delete_start_cache", "probe_len", "test", "stage", "fingerprint")
MANIFEST = "e2_full_manifest.json"
RESUME = "full_resume.pt"          # latents, scales, optimizer, history
MOMENTS = "full_moments.pt"        # the latents' Adam moments, a second file so that no write needs 11 GB free


def load_cfg(params="e1_params.json") -> dict:
    over = json.load(open(params)) if os.path.exists(params) else {}
    over.pop("stage", None)
    cfg = {**CFG, **over}
    unknown = set(cfg) - set(CFG) - {"test", "fingerprint"}
    assert not unknown, f"unknown settings: {unknown}"
    os.makedirs(os.path.join(cfg["out_dir"], "data"), exist_ok=True)
    os.makedirs(os.path.join(cfg["out_dir"], "on"), exist_ok=True)
    return cfg


def run_fingerprint(cfg) -> str:
    here = os.path.dirname(os.path.abspath(L.__file__))
    fixed = {k: v for k, v in cfg.items() if k not in FREE}
    return E.fingerprint(fixed, [os.path.join(here, f) for f in
                                 ("e1_lib.py", "e2_scale_opd.py", "s1_run.py", "e2_run.py", "e2_full.py")])


# ----------------------------------------------------------------------------
# The straight-through linear
# ----------------------------------------------------------------------------

class _STE(torch.autograd.Function):
    """Value: s * codes. Backward: keeps dL/dw on the module and returns LSQ's dL/dtheta."""

    @staticmethod
    def forward(ctx, theta, mod):
        ctx.mod = mod
        return E2.ScaleLinear.weight_rotated(mod)

    @staticmethod
    def backward(ctx, grad):
        return ctx.mod.accumulate(grad), None


class FullLinear(E2.ScaleLinear):
    """A ScaleLinear whose integer codes follow a latent weight. Buffers added by make_full:
    zero (out, groups), resid int8 (x - q in units of 1/254; -128 marks a clipped latent).

    By default theta gets the same derivative as in the scales-only arm (dw/ds = code), so the
    two arms differ only in whether the latents train. Set lsq_scale_grad for LSQ's version."""

    lsq_scale_grad = False

    def weight_rotated(self) -> torch.Tensor:
        if torch.is_grad_enabled() and self.theta.requires_grad:
            return _STE.apply(self.theta, self)
        return super().weight_rotated()

    def accumulate(self, grad: torch.Tensor) -> torch.Tensor:
        g = grad.float()
        self.gw = g.clone() if self.gw is None else self.gw.add_(g)
        if self.lsq_scale_grad:                          # dw/ds with the rounding term
            d = torch.where(self.resid == -128, self.codes.float(), self.resid.float() / -254.0)
        else:                                            # as the scales-only arm: dw/ds = code
            d = self.codes.float()
        n_out, groups = self.theta.shape
        return (g * d).reshape(n_out, groups, self.group).sum(-1) * self.scales().detach()

    @torch.no_grad()
    def set_latent(self, latent: torch.Tensor) -> None:
        """Recompute codes and residuals from a latent on this module's device and the current s."""
        n_out, groups = self.theta.shape
        x = latent.float().reshape(n_out, groups, self.group) / self.scales().unsqueeze(-1)
        z = self.zero.float().unsqueeze(-1)
        q = (x.round() + z).clamp(0, 3)                  # as s1_run.start_codes, so theta = 0 gives its codes
        x = x + z
        r = ((x - q).clamp(-0.5, 0.5) * 254).round()
        r[(x < -1e-4) | (x > 3 + 1e-4)] = -128
        self.codes = (q - z).reshape(n_out, -1).to(torch.int8)
        self.resid = r.reshape(n_out, -1).to(torch.int8)
        self._cache = None


def full_modules(model) -> dict:
    return {n: m for n, m in model.named_modules() if isinstance(m, FullLinear)}


def make_full(model, quant: dict, latents: dict) -> dict:
    """Turn a student built from codes (no rotation) into the FULL student, in place."""
    mods = {n: m for n, m in model.named_modules() if isinstance(m, E2.ScaleLinear)}
    assert set(mods) == set(latents) == set(quant), "latents and linears differ"
    for n, m in mods.items():
        m.__class__ = FullLinear
        dev = m.codes.device
        m.gw = None
        m.register_buffer("zero", quant[n][2].to(torch.int8).to(dev))
        m.register_buffer("resid", torch.zeros_like(m.codes))
    refresh(model, latents)
    return mods


def refresh(model, latents: dict) -> None:
    for n, m in full_modules(model).items():
        m.set_latent(latents[n].to(m.theta.device))


def move_resid(model, device) -> None:
    """The residuals are not needed for rollouts; keeping them off the GPU leaves ON's room for the KV cache."""
    for m in full_modules(model).values():
        m.resid = m.resid.to(device)


def round_stochastic(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """fp32 (non-negative) to bf16, up or down with the probability that keeps the mean. Without this a
    second moment with beta2 = 0.999 would not move: one step is smaller than bf16's spacing."""
    bits = x.contiguous().view(torch.int32)
    u = torch.randint(0, 1 << 16, bits.shape, generator=gen, device=x.device, dtype=torch.int32)
    return ((bits + u) & -65536).view(torch.float32).to(torch.bfloat16)


class LatentAdam:
    """Adam (no weight decay) on latents held in CPU RAM, computed on the GPU tensor by tensor."""

    def __init__(self, latents: dict, lr: float, eps: float, state_dtype: str, seed: int,
                 betas=(0.9, 0.999)):
        self.latents, self.lr, self.eps, self.betas, self.seed = latents, lr, eps, betas, seed
        self.dtype = getattr(torch, state_dtype)
        self.m = {n: torch.zeros_like(v, dtype=self.dtype) for n, v in latents.items()}
        self.v = {n: torch.zeros_like(v, dtype=self.dtype) for n, v in latents.items()}
        self.t = 0

    @torch.no_grad()
    def update(self, index: int, name: str, grad: torch.Tensor) -> torch.Tensor:
        """One step for one tensor (after self.t was advanced). Returns the new latent, on grad's device."""
        dev = grad.device
        b1, b2 = self.betas
        m = self.m[name].to(dev).float().mul_(b1).add_(grad, alpha=1 - b1)
        v = self.v[name].to(dev).float().mul_(b2).addcmul_(grad, grad, value=1 - b2)
        step = (m / (1 - b1 ** self.t)) / ((v / (1 - b2 ** self.t)).sqrt_().add_(self.eps))
        new = self.latents[name].to(dev) - self.lr * step
        self.m[name].copy_(m.to(self.dtype))
        if self.dtype == torch.bfloat16:
            gen = torch.Generator(device=dev).manual_seed((self.seed * 1000003 + self.t * 1009 + index) % (2 ** 62))
            self.v[name].copy_(round_stochastic(v, gen))
        else:
            self.v[name].copy_(v)
        self.latents[name].copy_(new)
        return new


def full_step(student, teacher, params, opt, lopt: LatentAdam, rollouts, kind: str, scaler_value: float,
              clip: float = 1.0) -> dict:
    """E2.train_step plus the latents. Theta and gains are clipped as in ON; the latents separately."""
    n_tok = sum(max(0, r["ids"].numel() - r["prompt_len"]) for r in rollouts)
    opt.zero_grad(set_to_none=True)
    mods = full_modules(student)
    for m in mods.values():
        m.gw = None
    total = 0.0
    for r in rollouts:
        s, _ = E2.sequence_loss(student, teacher, r["ids"], r["prompt_len"], kind,
                                scale=scaler_value / max(1, n_tok))
        total += s
    finite, sq = True, 0.0
    for p in params:
        if p.grad is not None:
            p.grad.div_(scaler_value)
            finite &= bool(torch.isfinite(p.grad).all())
    for m in mods.values():
        if m.gw is not None:
            m.gw.div_(scaler_value).mul_(m.resid != -128)       # straight-through only inside the range
            part = float(m.gw.double().pow(2).sum())
            finite &= math.isfinite(part)
            sq += part
    info = {"loss": total / max(1, n_tok), "tokens": n_tok}
    if not finite or not math.isfinite(total):
        for m in mods.values():
            m.gw = None
        return dict(info, skipped=True, grad_norm=float("nan"), latent_grad_norm=float("nan"))
    norm = torch.nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    lnorm = math.sqrt(sq)
    coef = min(1.0, clip / (lnorm + 1e-6))
    lopt.t += 1
    for i, (n, m) in enumerate(sorted(mods.items())):
        g = m.gw.mul_(coef) if m.gw is not None else torch.zeros(m.codes.shape, device=m.theta.device)
        m.gw = None
        m.set_latent(lopt.update(i, n, g))                      # with the new theta
    return dict(info, skipped=False, grad_norm=float(norm), latent_grad_norm=lnorm)


# ----------------------------------------------------------------------------
# Compact codes (a trained FULL model is codes + theta + gains)
# ----------------------------------------------------------------------------

def pack2(q: torch.Tensor) -> torch.Tensor:
    f = q.reshape(-1).to(torch.uint8)
    f = torch.cat([f, f.new_zeros((-f.numel()) % 4)]).reshape(-1, 4)
    return f[:, 0] | f[:, 1] << 2 | f[:, 2] << 4 | f[:, 3] << 6


def unpack2(p: torch.Tensor, shape) -> torch.Tensor:
    f = torch.stack([(p >> s) & 3 for s in (0, 2, 4, 6)], 1).reshape(-1)
    return f[:math.prod(shape)].reshape(shape)


def model_state(student, tokens: int) -> dict:
    codes = {n: pack2(m.codes.cpu() + m.zero.cpu().repeat_interleave(m.group, 1)) for n, m in
             full_modules(student).items()}
    return dict(params=E2.state_to_save(student), codes=codes, tokens=tokens)


def load_model_state(model, state: dict) -> None:
    """Into a plain student (e2_run.load_student) after trainable_parameters()."""
    mods = {n: m for n, m in model.named_modules() if isinstance(m, E2.ScaleLinear)}
    assert set(mods) == set(state["codes"])
    for n, m in mods.items():
        q = unpack2(state["codes"][n], m.codes.shape).to(torch.int8).to(m.codes.device)
        m.codes.copy_(q - m.zero.repeat_interleave(m.group, 1))        # ScaleLinear codes are centred
    E2.load_trained(model, state["params"])


def attach_zero(model, quant: dict) -> None:
    for n, m in model.named_modules():
        if isinstance(m, E2.ScaleLinear):
            m.register_buffer("zero", quant[n][2].to(torch.int8).to(m.codes.device))


def save_atomic(cfg, obj, name) -> None:
    """Write beside the old file and rename over it, so a killed session keeps the old one."""
    dst = E.path(cfg, name)
    torch.save(obj, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


# ----------------------------------------------------------------------------
# Inputs: the ON run, an earlier FULL session, S1
# ----------------------------------------------------------------------------

def find_manifest(cfg, name):
    found = [(R.read_json(f, {}).get("tokens", 0), f) for f in
             glob.glob(os.path.join(cfg["input_dir"], "**", name), recursive=True)]
    return max(found)[1] if found else None


def import_on(cfg) -> None:
    """Copy what FULL needs from the finished ON run into out_dir."""
    info_path = E.path(cfg, "on", "on_info.json")
    if os.path.exists(info_path):
        return
    f = find_manifest(cfg, "e2_manifest.json")
    if f is None:
        raise SystemExit(f"no ON run (e2_manifest.json) under {cfg['input_dir']}: attach the finished qr-topic-b-e2")
    src = os.path.dirname(f)
    need = ["ON.json", "ON_half.json", "on.pt", "data/eval.json", "data/prompts.json", "data/traces.jsonl"]
    if not cfg["lrs_latent"]:
        need.remove("data/traces.jsonl")
    missing = [n for n in need if not os.path.exists(os.path.join(src, n))]
    if missing:
        raise SystemExit(f"the ON run in {src} is not finished: {missing} missing")
    on = R.read_json(os.path.join(src, "ON.json"))
    bad = [k for k in R.SHARED if k != "batch_size" and on["protocol"].get(k) != cfg[k]]
    if bad:
        raise SystemExit(f"the ON run used other settings: { {k: on['protocol'].get(k) for k in bad} }")
    if on["trained_tokens"] != R.read_json(f)["tokens"]:
        raise SystemExit(f"the ON run in {src} is not finished: ON.json is from an earlier training state")
    for n in need:
        if n.startswith("data/"):
            shutil.copyfile(os.path.join(src, n), E.path(cfg, n))
    for a in ON_ARMS:
        if os.path.exists(os.path.join(src, f"{a}.json")):
            shutil.copyfile(os.path.join(src, f"{a}.json"), E.path(cfg, "on", f"{a}.json"))
    train = json.loads(torch.load(os.path.join(src, "on.pt"), map_location="cpu")["cfg"])
    sweep = R.read_json(os.path.join(src, "sweep.json"), {})
    on_cfg = R.read_json(os.path.join(src, "run_config_e2.json"))["cfg"]
    R.write_json(dict(train=train, sweep_pool=on_cfg["sweep_pool"], tokens=on["trained_tokens"],
                      half_tokens=R.read_json(os.path.join(src, "ON_half.json"))["trained_tokens"],
                      rounds=len(R.read_json(os.path.join(src, "history.json"), [])),
                      heldout_tokens=sweep.get("heldout_tokens"), fingerprint=R.read_json(f)["fingerprint"],
                      extended=R.read_json(f).get("extended", False)),
                 info_path)


def on_info(cfg) -> dict:
    return R.read_json(E.path(cfg, "on", "on_info.json"))


def copy_s1(cfg) -> None:
    for arm, r in R.s1_results(cfg).items():
        os.makedirs(E.path(cfg, "s1"), exist_ok=True)
        R.write_json(r, E.path(cfg, "s1", f"{arm}.json"))


def restore(cfg, fp) -> None:
    """Copy an earlier FULL session's output into out_dir."""
    mine = E.path(cfg, MANIFEST)
    if not os.path.exists(mine):
        f = find_manifest(cfg, MANIFEST)
        if f is not None:
            m = R.read_json(f)
            if m["fingerprint"] != fp:
                raise SystemExit(f"{f} was made by other code or settings ({m['fingerprint']} != {fp})")
            src = os.path.dirname(f)
            for root, _, files in os.walk(src):
                dst = os.path.join(cfg["out_dir"], os.path.relpath(root, src))
                os.makedirs(dst, exist_ok=True)
                for n in files:
                    if n.endswith(".tmp"):               # half-written by a killed session
                        continue
                    shutil.copyfile(os.path.join(root, n), os.path.join(dst, n))
            print(f"restored from {src}: {m['tokens']} trained tokens", flush=True)
    m = R.read_json(mine)
    if m is None:
        if cfg["require_resume"]:
            raise SystemExit(f"require_resume, but no {MANIFEST} under {cfg['input_dir']}")
        R.write_json(dict(fingerprint=fp, tokens=0), mine)
    elif m["fingerprint"] != fp:
        raise SystemExit(f"{mine} was made by other code or settings ({m['fingerprint']} != {fp})")


def trained_tokens(cfg) -> int:
    return R.read_json(E.path(cfg, MANIFEST), {}).get("tokens", 0)


def prepare(cfg):
    if os.path.exists(cfg["pack_path"]) and os.path.exists(cfg["latent_path"]):
        return
    start_dir = S.checkpoint_dir(cfg["start_id"])
    state = S.read_state(start_dir)
    quant = S.start_codes(state, cfg["group_size"])
    rest = {k: v.clone() for k, v in state.items() if S.QKEY not in k and k[:-len(".weight")] not in quant}
    latents = {n: state[n + ".weight"].float() for n in quant}
    del state
    for obj, path in ((dict(start=quant, rest=rest), cfg["pack_path"]), (latents, cfg["latent_path"])):
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
    if cfg["delete_start_cache"] and not os.path.isdir(cfg["start_id"]):
        shutil.rmtree(os.path.dirname(os.path.dirname(start_dir)), ignore_errors=True)


# ----------------------------------------------------------------------------
# Sweep and training
# ----------------------------------------------------------------------------

def load_pair(cfg):
    """(teacher, FULL student, latents, params, tok, dev, eos)."""
    teacher, student, tok, dev, eos = R.load_pair(cfg)
    latents = torch.load(cfg["latent_path"])
    make_full(student, torch.load(cfg["pack_path"])["start"], latents)
    params = E2.trainable_parameters(student)
    return teacher, student, latents, params, tok, dev, eos


def probe(cfg, student, teacher):
    R.memory_probe(cfg, student, teacher)          # one backward at the longest length, weight gradients included
    for m in full_modules(student).values():
        m.gw = None


def make_latent_opt(cfg, latents, lr, seed) -> LatentAdam:
    return LatentAdam(latents, lr, cfg["latent_eps"], cfg["state_dtype"], seed)


def sweep(cfg, deadline):
    teacher, student, latents, params, tok, dev, eos = load_pair(cfg)
    info = on_info(cfg)
    tc = info["train"]
    rows = E.read_jsonl(R.data(cfg, "traces.jsonl"))
    cut, held = len(rows), 0                                        # e2_run's split
    while cut > 1 and held < info["heldout_tokens"]:
        cut -= 1
        held += R.n_response(rows[cut:cut + 1])
    rows = [dict(ids=torch.tensor(r["ids"]), prompt_len=r["prompt_len"]) for r in rows]
    probe(cfg, student, teacher)
    init = E2.state_to_save(student)
    scaler = 2.0 ** 12 if next(teacher.parameters()).dtype == torch.float16 else 1.0
    per = max(1, tc["buffer"] // tc["updates"])
    res = R.read_json(E.path(cfg, "sweep_latent.json"), {"loss": {}})
    for lr in cfg["lrs_latent"]:
        if str(lr) in res["loss"]:
            continue
        for n, v in torch.load(cfg["latent_path"]).items():
            latents[n].copy_(v)
        E2.load_trained(student, init)
        refresh(student, latents)
        opt = R.make_optimizer(params, tc["lr_theta"], tc["lr_norm"])
        lopt = make_latent_opt(cfg, latents, lr, tc["seed"])
        E2.set_checkpointing(student, True)
        t0 = time.time()
        for i in range(0, cut, per):
            if deadline and time.time() > deadline:
                return
            full_step(student, teacher, params, opt, lopt, rows[i:min(i + per, cut)], tc["kind"], scaler, tc["clip"])
        E2.set_checkpointing(student, False)
        with torch.no_grad():
            parts = [E2.sequence_loss(student, teacher, r["ids"], r["prompt_len"], tc["kind"], backward=False)
                     for r in rows[cut:]]
        res["loss"][str(lr)] = sum(p[0] for p in parts) / max(1, sum(p[1] for p in parts))
        R.write_json(res, E.path(cfg, "sweep_latent.json"))
        print(f"lr_latent {lr}: held-out loss {res['loss'][str(lr)]:.4f} ({time.time() - t0:.0f} s)", flush=True)
    finite = {k: v for k, v in res["loss"].items() if math.isfinite(v)}
    assert finite, f"every learning rate gave a non-finite loss: {res}"
    res["lr_latent"] = float(min(finite, key=finite.get))
    R.write_json(res, E.path(cfg, "sweep_latent.json"))


def train_loop(cfg, student, teacher, latents, tok, prompts, tc: dict, lr_latent: float, target: int,
               half_at: int, eos: set, deadline=None, log=print) -> list:
    """E2.train's loop (same prompt order, rollout seeds, shuffles, schedule) with full_step.
    Resumes from out_dir/full_resume.pt. Writes full_half.pt when `half_at` tokens are passed."""
    student.eval()
    teacher.eval()
    params = E2.trainable_parameters(student)
    opt = R.make_optimizer(params, tc["lr_theta"], tc["lr_norm"])
    lopt = make_latent_opt(cfg, latents, lr_latent, tc["seed"])
    fixed = json.dumps(dict(train={k: v for k, v in tc.items() if k not in E2._FREE_ON_RESUME},
                            lr_latent=lr_latent, eps=cfg["latent_eps"], state=cfg["state_dtype"]), sort_keys=True)
    step, hist = 0, []
    path = E.path(cfg, RESUME)
    for name in (RESUME, MOMENTS, "full.pt", "full_half.pt"):     # left by a killed write
        if os.path.exists(E.path(cfg, name) + ".tmp"):
            os.remove(E.path(cfg, name) + ".tmp")
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", mmap=True)
        assert ck["cfg"] == fixed, f"{path} was made with other settings: {ck['cfg']} != {fixed}"
        E2.load_trained(student, ck["params"])
        opt.load_state_dict(ck["opt"])
        for n in latents:
            latents[n].copy_(ck["latents"][n])
        lopt.t, step, hist = ck["latent_step"], ck["step"], ck["history"]
        del ck
        if os.path.exists(E.path(cfg, MOMENTS)):
            mom = torch.load(E.path(cfg, MOMENTS), map_location="cpu", mmap=True)
            for n in latents:
                lopt.m[n].copy_(mom["m"][n])
                lopt.v[n].copy_(mom["v"][n])
            if mom["step"] != step:                       # killed between the two writes
                log(f"WARNING: latent Adam moments are from round {mom['step']}, the rest from round {step}")
            del mom
        else:                                             # killed during the very first save
            log("WARNING: no latent Adam moments saved; they restart at zero")
            lopt.t = 0
        refresh(student, latents)
        log(f"resumed at round {step}")
    start = start_codes_of(cfg)
    fp = R.read_json(E.path(cfg, MANIFEST), {}).get("fingerprint")
    saved = step

    def tokens():
        return sum(h["tokens"] for h in hist)

    def save():
        save_atomic(cfg, dict(latents=latents, latent_step=lopt.t, step=step, history=hist,
                              params=E2.state_to_save(student), opt=opt.state_dict(), cfg=fixed), RESUME)
        save_atomic(cfg, dict(m=lopt.m, v=lopt.v, step=step), MOMENTS)
        save_atomic(cfg, model_state(student, tokens()), "full.pt")
        R.write_json(hist, E.path(cfg, "history.json"))
        R.write_json(dict(fingerprint=fp, tokens=tokens()), E.path(cfg, MANIFEST))

    scaler = 2.0 ** 12 if next(teacher.parameters()).dtype == torch.float16 else 1.0
    order = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(tc["seed"])).tolist()
    n_buf, last, bad, t0 = tc["buffer"], 0.0, 0, time.time()
    device = next(student.parameters()).device
    while tokens() < target:
        r0 = time.time()
        if deadline and r0 + 1.3 * last > deadline:
            log("time budget: not starting another round")
            break
        max_new = [m for s, m in tc["max_new_schedule"] if step >= s][-1]
        take = [prompts[order[(step * n_buf + i) % len(order)]] for i in range(n_buf)]
        move_resid(student, "cpu")
        rollouts = E2.rollout(student, tok, take, max_new, tc, tc["seed"] + step, set(eos or ()), deadline)
        move_resid(student, device)
        if rollouts is None:
            log("time budget: unfinished round dropped")
            break
        r1 = time.time()
        shuffle = torch.randperm(n_buf, generator=torch.Generator().manual_seed(tc["seed"] * 1000003 + step)).tolist()
        E2.set_checkpointing(student, True)
        infos = [full_step(student, teacher, params, opt, lopt, [rollouts[j] for j in shuffle[u::tc["updates"]]],
                           tc["kind"], scaler, tc["clip"]) for u in range(tc["updates"])]
        E2.set_checkpointing(student, False)
        step += 1
        done = [i for i in infos if not i["skipped"]]
        n_tok = sum(i["tokens"] for i in infos)
        last = time.time() - r0
        mods = full_modules(student)
        changed = sum(int((m.codes.cpu() != start[n]).sum()) for n, m in mods.items())
        mean = lambda k: sum(i[k] for i in done) / len(done) if done else float("nan")
        info = dict(step=step, max_new=max_new, seconds=time.time() - t0, gen_seconds=r1 - r0,
                    train_seconds=time.time() - r1, tokens=n_tok,
                    loss=sum(i["loss"] * i["tokens"] for i in done) / max(1, sum(i["tokens"] for i in done)),
                    updates=len(done), skipped=len(infos) - len(done), grad_norm=mean("grad_norm"),
                    latent_grad_norm=mean("latent_grad_norm"),
                    codes_changed=changed / sum(m.codes.numel() for m in mods.values()),
                    clipped=sum(int((m.resid == -128).sum()) for m in mods.values()) /
                    sum(m.codes.numel() for m in mods.values()),
                    loop_frac=sum(r["finish_reason"] == "loop_stop" for r in rollouts) / n_buf,
                    cut_frac=sum(r["finish_reason"] == "length" for r in rollouts) / n_buf)
        hist.append(info)
        log(info)
        bad = 0 if info["updates"] else bad + 1
        if bad >= 2:
            raise RuntimeError("two rounds in a row with every update non-finite")
        half = tokens() >= half_at and not os.path.exists(E.path(cfg, "full_half.pt"))
        if half:
            save_atomic(cfg, model_state(student, tokens()), "full_half.pt")
        if half or step % cfg["save_every"] == 0:
            save()
            saved = step
    # also when a session died during its last save: the manifest, written last, is then behind
    if step != saved or R.read_json(E.path(cfg, MANIFEST), {}).get("tokens", 0) != tokens():
        save()
    return hist


def start_codes_of(cfg) -> dict:
    """Centred start codes per linear, for the share of codes that FULL changed."""
    g = cfg["group_size"]
    return {n: (c.to(torch.int8) - z.to(torch.int8).repeat_interleave(g, 1))
            for n, (c, s, z) in torch.load(cfg["pack_path"])["start"].items()}


def train(cfg, deadline):
    teacher, student, latents, params, tok, dev, eos = load_pair(cfg)
    info = on_info(cfg)
    tc = {**E2.CFG, **info["train"], "gen_batch": cfg["gen_batch"]}
    lr = R.read_json(E.path(cfg, "sweep_latent.json"))["lr_latent"] if cfg["lrs_latent"] else cfg["lr_latent"]
    if not cfg["lrs_latent"]:                                  # the sweep already probed
        probe(cfg, student, teacher)
    prompts = json.load(open(R.data(cfg, "prompts.json")))[info["sweep_pool"]:]     # as ON
    train_loop(cfg, student, teacher, latents, tok, prompts, tc, lr, info["tokens"], info["half_tokens"], eos,
               deadline, log=lambda x: print(x, flush=True))


# ----------------------------------------------------------------------------
# Evaluation and gates
# ----------------------------------------------------------------------------

def worker(cfg, name, deadline=None):
    if E.done(cfg, name):
        print("skip (done):", name)
        return
    L.seed_all(cfg["seed"])
    model, tok, dev = R.load_student(cfg)
    attach_zero(model, torch.load(cfg["pack_path"])["start"])
    E2.trainable_parameters(model)
    state = torch.load(E.path(cfg, "full.pt" if name == "FULL" else "full_half.pt"), map_location="cpu")
    load_model_state(model, state)
    E2.set_weight_cache(model, True)
    R.check_finite(model, tok, dev, name)
    rows = json.load(open(R.data(cfg, "eval.json")))
    if name == "FULL_half":
        rows = rows[:cfg["half_n"]]
    reqs = [dict(key=r["uid"], prompt=r["prompt"], max_new=r["max_new"]) for r in rows]
    golds = {r["uid"]: (r["gold"], "") for r in rows}
    t0 = time.time()
    recs = S.generate_into(cfg, model, tok, dev, reqs, E.path(cfg, f"{name}_generations.jsonl"), golds, deadline,
                           E.eos_ids(model, tok))
    if len(recs) < len(reqs):
        print(f"{name}: stopped at {len(recs)}/{len(reqs)} (time budget); not finalised")
        return
    R.write_json(dict(arm=name, fingerprint=cfg.get("fingerprint"), trained_tokens=state["tokens"],
                      gen_seconds=time.time() - t0, gen_tokens=sum(r["n_tokens"] for r in recs),
                      math=L.summarize(recs), per_problem_math=L.per_problem_acc(recs),
                      protocol={k: cfg[k] for k in R.SHARED}), E.path(cfg, f"{name}.json"))


def gates(on, full, base=None, onq=None, refit=None, on_half=None, meantheta=None, extended=False) -> dict:
    """The S2 kill/go rules on per-problem accuracies ({uid: 0..1}), paired over shared problems."""
    d, eps = {}, R.EPS
    d["full_minus_on"] = L.paired_bootstrap(on, full)
    kill_equal = d["full_minus_on"]["mean_diff"] >= 0.05 - eps
    verdicts = ["KILL equal-budget claim"] if kill_equal else []
    if on_half is not None:
        d["on_half_to_full"] = L.paired_bootstrap(on_half, on)
    if base is None or onq is None:
        d["missing"] = "S1 A_start / A_onq: rho, KILL scale-only and GO are not computed"
        d["verdict"] = verdicts or ["incomplete"]
        return d
    keys = sorted(set(on) & set(full) & set(base) & set(onq))
    mean = lambda x: sum(x[k] for k in keys) / len(keys)
    gap = mean(onq) - mean(base)
    rho = (mean(on) - mean(base)) / gap if gap > 0 else None
    d.update(rho=rho, rho_full=(mean(full) - mean(base)) / gap if gap > 0 else None,
             on_minus_start=L.paired_bootstrap(base, on))
    if refit is not None:
        d["on_minus_refit"] = L.paired_bootstrap(refit, on)
    if meantheta is not None and mean(on) != mean(base):
        common = sorted(set(keys) & set(meantheta))
        d["mean_theta_share_of_gain"] = (sum(meantheta[k] for k in common) / len(common) - mean(base)) / (
            mean(on) - mean(base))
        if mean(on) > mean(base) and d["mean_theta_share_of_gain"] >= 0.7 - eps:
            d["mechanism"] = "per-linear rescaling keeps 70% or more of the gain: change the claim"
    if rho is not None and rho < 0.3 - eps and "on_half_to_full" in d:
        if d["on_half_to_full"]["mean_diff"] < 0.05 - eps:
            verdicts.append("KILL scale-only")
        elif extended:
            verdicts.append("GRAY: rho < 0.3 and still rising after the one extension: no more method GPU; "
                            "write the diagnostic")
        else:
            verdicts.append("rho < 0.3 but still rising: one extension, train_tokens x 1.5")
    if not verdicts:
        if refit is None:
            d["missing"] = "S1 A_refit: GO is not computed"
            verdicts = ["incomplete"]
        else:
            go = (rho is not None and rho >= 0.5 - eps and d["on_minus_start"]["mean_diff"] >= 0.10 - eps
                  and d["on_minus_start"]["ci95"][0] > 0 and mean(on) >= mean(full) - 0.03 - eps
                  and d["on_minus_refit"]["mean_diff"] >= 0.05 - eps)
            verdicts = ["GO" if go else "GRAY: no more method GPU; write the diagnostic"]
    d["verdict"] = verdicts
    return d


def analyse(cfg):
    res = {a: R.read_json(E.path(cfg, f"{a}.json")) for a in ARMS if E.done(cfg, a)}
    res.update({a: R.read_json(E.path(cfg, "on", f"{a}.json")) for a in ON_ARMS
                if os.path.exists(E.path(cfg, "on", f"{a}.json"))})
    res.update(R.s1_results(cfg))
    acc = {a: r["math"]["accuracy"] for a, r in res.items()}
    d = dict(trained_tokens=trained_tokens(cfg), on_trained_tokens=on_info(cfg)["tokens"], accuracy=acc)
    pp = lambda a: res[a]["per_problem_math"] if a in res else None
    if "FULL" in res and "ON" in res:
        d.update(gates(pp("ON"), pp("FULL"), pp("A_start"), pp("A_onq"), pp("A_refit"), pp("ON_half"),
                       pp("ON_meantheta"), extended=on_info(cfg).get("extended", False)))
    if "FULL" in res and "FULL_half" in res:
        d["full_half_to_full"] = L.paired_bootstrap(pp("FULL_half"), pp("FULL"))
    print(json.dumps(d, indent=1))
    R.write_json(d, E.path(cfg, "decision.json"))
    return d


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------

def phase(cfg, name, deadline):
    params = R.data(cfg, "cfg.json")
    L.save_json(cfg, params)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--phase", name, "--params", params,
           "--deadline", str(deadline)]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run(cmd, check=True, env=env, timeout=max(60.0, deadline - time.time()) + 900)
    except subprocess.TimeoutExpired:
        print(f"{name}: killed after the time budget; the last checkpoint is kept", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="e1_params.json")
    ap.add_argument("--phase", choices=["prepare", "sweep", "train"])
    ap.add_argument("--worker")
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.params)
    if a.worker:
        return worker(cfg, a.worker, a.deadline)
    if a.phase:
        return prepare(cfg) if a.phase == "prepare" else {"sweep": sweep, "train": train}[a.phase](cfg, a.deadline)

    t0 = float(os.environ.get("E2_T0") or time.time())
    deadline = t0 + cfg["budget_hours"] * 3600 - cfg["margin_minutes"] * 60
    assert L.answers_match("\\frac{1}{2}", "0.5"), "answer checker is not working (math-verify)"
    bigger = R.s1_gate(cfg)              # as ON: may raise math_n, before the fingerprint
    fp = run_fingerprint(cfg)
    restore(cfg, fp)
    import_on(cfg)                       # before any GPU work, so a wrong attachment fails at once
    copy_s1(cfg)
    if bigger and set(R.REFS) - set(R.s1_results(cfg)):
        raise SystemExit(f"no reference arms on {cfg['math_n']} problems: finish the ON run (it runs them) and "
                         "attach its output")
    env = dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__)
    import transformers
    env["transformers"] = transformers.__version__
    L.save_json(dict(cfg=cfg, env=env, fingerprint=fp, on=on_info(cfg)), E.path(cfg, "run_config_e2_full.json"))
    print(env)

    target = on_info(cfg)["tokens"]
    train_deadline = deadline - cfg["eval_reserve_hours"] * 3600
    if not os.path.exists(cfg["pack_path"]) or not os.path.exists(cfg["latent_path"]):
        phase(cfg, "prepare", deadline)
    if trained_tokens(cfg) < target and cfg["lrs_latent"] and \
            "lr_latent" not in R.read_json(E.path(cfg, "sweep_latent.json"), {}):
        phase(cfg, "sweep", train_deadline)
        if "lr_latent" not in R.read_json(E.path(cfg, "sweep_latent.json"), {}):
            print("sweep not finished (time budget): start another session")
            return
    if trained_tokens(cfg) < target and time.time() < train_deadline:
        phase(cfg, "train", train_deadline)
    if trained_tokens(cfg) < target:
        print(f"training at {trained_tokens(cfg)}/{target} tokens: start another session")
        return
    cfg["fingerprint"] = f"{fp}-{trained_tokens(cfg)}"
    failed = E.run_arms(cfg, list(ARMS), script=__file__, deadline=deadline)
    analyse(cfg)
    if failed:
        raise SystemExit(f"arms failed: {failed}")
    if all(E.done(cfg, a) for a in ARMS) and not cfg["keep_checkpoint"]:
        for name in (RESUME, MOMENTS):               # 11 GB nobody needs; full.pt keeps the trained model
            if os.path.exists(E.path(cfg, name)):
                os.remove(E.path(cfg, name))


if __name__ == "__main__":
    main()
