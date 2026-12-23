"""E2 core: on-policy distillation that trains only group scales and RMSNorm gains.

The student keeps frozen integer codes. Each quantized linear computes what a
deployment would: rotate the input, multiply by scale * code, rotate the output back.
The only trainable tensors are theta (per-group scale = s0 * exp(theta)) and the
RMSNorm gains, held in fp32 while the model runs in fp16.

Loss per response token: teacher vs student next-token distributions, with the
candidate-wise Dynamic KL of OnQ (arXiv 2610.29378, eq. 3 and appendix A.3) over the
union of both top-k sets plus one residual bucket. "fkl" and "rkl" are also available.

The lm_head is not quantized and not trained; each model uses its own copy.

The student is built either with E1's quantizer (build_student) or from a stored
(codes, scale, zero) checkpoint (build_student_from_codes). train() then alternates
between sampling a buffer of rollouts and taking several optimizer steps on it.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import e1_lib as L


class ScaleLinear(nn.Module):
    """y = U (S * C) V^T x with frozen centred codes C and group scales S = s0 * exp(theta).

    With gradients on, the weight is rebuilt from theta on every call. With the cache on
    (set_weight_cache) and gradients off, the dense fp16 W_eff = U (S*C) V^T is built once
    and reused, so decoding costs what an ordinary linear costs.
    """

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, group: int,
                 rin: Optional[L.RHT], rout: Optional[L.RHT], dtype: torch.dtype,
                 bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("codes", codes.to(torch.int8))        # (out, in), rotated basis
        self.register_buffer("scale0", scale.detach().float().clone())     # (out, n_groups)
        self.theta = nn.Parameter(torch.zeros_like(self.scale0))
        # Qwen2 q/k/v projections carry a bias, which stays frozen
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.group, self.rin, self.rout, self.dtype = group, rin, rout, dtype
        self.use_cache, self._cache = False, None

    def scales(self) -> torch.Tensor:
        return self.scale0 * torch.exp(self.theta)

    def weight_rotated(self) -> torch.Tensor:
        cols = self.codes.shape[1]
        s = self.scales().repeat_interleave(self.group, dim=1)[:, :cols]
        return (s * self.codes.float()).to(self.dtype)             # multiply in fp32, round once

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            self._cache = None                                     # theta is about to change
        elif self.use_cache:
            if self._cache is None:
                self._cache = self.dense_weight().to(self.dtype)
            return nn.functional.linear(x, self._cache, self.bias)
        shape = x.shape[:-1]
        h = x.reshape(-1, x.shape[-1])
        if self.rin is not None:                                   # x V, in fp32 against fp16 overflow
            h = self.rin.right(h.float()).to(self.dtype)
        y = nn.functional.linear(h, self.weight_rotated())
        if self.rout is not None:                                  # y U^T = (U y')^T
            y = (self.rout.signs * self.rout._blockmul(y.float())).to(self.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape, y.shape[-1])

    @torch.no_grad()
    def dense_weight(self) -> torch.Tensor:
        """W_eff in the original basis, fp32."""
        w = self.weight_rotated().float()
        if self.rin is not None:
            w = self.rin.right_T(w)
        if self.rout is not None:
            w = self.rout.signs.unsqueeze(1) * self.rout._blockmul(w.t()).t()
        return w


def set_weight_cache(model, on: bool) -> None:
    """Turn dense-weight caching on for rollouts or evaluation; off frees the cache.
    Anything that edits theta outside train_step/load_trained must call this again."""
    for m in model.modules():
        if isinstance(m, ScaleLinear):
            m.use_cache, m._cache = on, None


def _swap(model, name: str, codes, scale, group: int, rin, rout, device) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name)
    old = getattr(parent, child)
    assert tuple(codes.shape) == tuple(old.weight.shape), (name, codes.shape, old.weight.shape)
    mod = ScaleLinear(codes, scale, group, rin, rout, old.weight.dtype, bias=old.bias)
    setattr(parent, child, mod.to(device))


def build_student(model, calib: torch.Tensor, arm: L.ArmConfig, device, log: Callable = print) -> dict:
    """Quantize `model` in place with E1's quantizer, then swap each linear for a ScaleLinear."""
    collect: Dict[str, dict] = {}
    stats = L.quantize_model(model, calib, arm, device, log=log, collect=collect)
    if not collect:
        raise ValueError(f"arm {arm.name}: nothing quantized")
    for name, c in collect.items():
        _swap(model, name, c["codes"], c["scale"], arm.spec.group_size, c["rin"], c["rout"], device)
    return stats


@torch.no_grad()
def build_student_from_codes(model, quant: Dict[str, tuple], rest: Dict[str, torch.Tensor], group: int,
                             device) -> None:
    """Student from a stored checkpoint, no rotation: `quant` is {linear: (codes 0..3, scale,
    zero)} and `rest` every other tensor, as in the "start"/"rest" entries of s1_run.s0()'s
    pack.pt. `model` is a freshly loaded FP model of the same architecture."""
    expected = {f"model.layers.{i}.{n}" for i in range(len(model.model.layers)) for n in L.LINEAR_NAMES}
    assert set(quant) == expected, ("linears differ from the model", sorted(expected ^ set(quant))[:5])
    params = dict(model.named_parameters())
    missing = [k for k in params if k not in rest and not (k.endswith(".weight") and k[:-len(".weight")] in quant)]
    assert not missing, ("tensors absent from the checkpoint", missing[:5])
    for k, v in rest.items():
        if k in params:                                            # a tied lm_head is listed once
            params[k].copy_(v.to(params[k].device))
    for name, (codes, scale, zero) in quant.items():
        n_out, n_in = codes.shape
        centred = codes.reshape(n_out, -1, group).to(torch.int8) - zero.to(torch.int8).unsqueeze(-1)
        _swap(model, name, centred.reshape(n_out, n_in), scale, group, None, None, device)


def trainable_parameters(model, what: str = "scales+norms") -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    out = []
    for m in model.modules():
        if isinstance(m, ScaleLinear) and "scales" in what:
            m.theta.requires_grad_(True)
            out.append(m.theta)
        elif "norms" in what and type(m).__name__.endswith("RMSNorm"):
            m.weight.data = m.weight.data.float()
            m.weight.requires_grad_(True)
            if not getattr(m, "_keeps_dtype", False):
                # HF computes weight * x.to(input dtype), so fp32 gains would hand fp32 to fp16 linears
                m.register_forward_hook(lambda _m, inp, out: out.to(inp[0].dtype))
                m._keeps_dtype = True
            out.append(m.weight)
    return out


def set_checkpointing(model, on: bool) -> None:
    """Recompute each decoder layer in backward, so only one layer's weights are materialised."""
    for layer in model.model.layers:
        if on and not hasattr(layer, "_plain_forward"):
            layer._plain_forward = layer.forward

            def fwd(hidden_states, *args, _f=layer._plain_forward, **kwargs):
                if torch.is_grad_enabled():
                    return checkpoint(_f, hidden_states, *args, use_reentrant=False, **kwargs)
                return _f(hidden_states, *args, **kwargs)

            layer.forward = fwd
        elif not on and hasattr(layer, "_plain_forward"):
            del layer.forward
            del layer._plain_forward


def distill_terms(t_logits: torch.Tensor, s_logits: torch.Tensor, kind: str = "dkl", k: int = 20,
                  eps: float = 1e-8) -> torch.Tensor:
    """Per-position divergence over the union of both top-k sets plus a residual bucket.
    t_logits, s_logits: (n, vocab). Returns (n,)."""
    t_logp = torch.log_softmax(t_logits.float(), -1)
    s_logp = torch.log_softmax(s_logits.float(), -1)
    k = min(k, t_logits.shape[-1])
    idx = torch.cat([t_logp.topk(k, -1).indices, s_logp.detach().topk(k, -1).indices], -1).sort(-1).values
    fresh = torch.ones_like(idx, dtype=torch.bool)
    fresh[:, 1:] = idx[:, 1:] != idx[:, :-1]                      # count each candidate once
    p = t_logp.gather(-1, idx).exp() * fresh
    q = s_logp.gather(-1, idx).exp() * fresh
    p = torch.cat([p, (1 - p.sum(-1, keepdim=True)).clamp(min=0)], -1)
    q = torch.cat([q, (1 - q.sum(-1, keepdim=True)).clamp(min=0)], -1)
    valid = torch.cat([fresh, torch.ones_like(fresh[:, :1])], -1)
    n_valid = valid.sum(-1, keepdim=True)
    p = (p + eps) / (1 + n_valid * eps)                           # smooth the teacher only
    lp, lq = p.log(), q.clamp(min=1e-12).log()
    fkl, rkl = p * (lp - lq), q * (lq - lp)
    if kind == "fkl":
        d = fkl
    elif kind == "rkl":
        d = rkl
    elif kind == "dkl":
        a = (p / (p + q)).detach()
        d = a * fkl + (1 - a) * rkl
    else:
        raise ValueError(kind)
    return (d * valid).sum(-1)


def sequence_loss(student, teacher, ids: torch.Tensor, prompt_len: int, kind: str, chunk: int = 512,
                  scale: float = 1.0, backward: bool = True) -> tuple:
    """Mean divergence over the response tokens of one rollout. Accumulates gradients of
    `scale * sum of divergences`. Returns (sum, number of tokens)."""
    device = next(student.parameters()).device
    x = ids.unsqueeze(0).to(device)
    start = prompt_len - 1                                         # position t predicts token t+1
    n = x.shape[1] - 1 - start
    if n <= 0:
        return 0.0, 0
    tdev = next(teacher.parameters()).device                       # may be the other T4
    with torch.no_grad():
        th = teacher.model(x.to(tdev), use_cache=False).last_hidden_state[0, start:start + n]
    with torch.set_grad_enabled(backward):                         # eval must not keep a graph
        sh = student.model(x, use_cache=False).last_hidden_state[0, start:start + n]
    head = student.lm_head
    leaf = sh.detach().requires_grad_(backward)                   # backprop the head chunk by chunk
    total = 0.0
    for c in range(0, n, chunk):
        with torch.no_grad():
            t_logits = teacher.lm_head(th[c:c + chunk]).to(device)
        d = distill_terms(t_logits, head(leaf[c:c + chunk]), kind).sum()
        if backward:
            (d * scale).backward()
        total += float(d.detach())
    if backward:
        sh.backward(leaf.grad)
    return total, n


def train_step(student, teacher, params, opt, rollouts: List[dict], kind: str, scaler_value: float,
               clip: float = 1.0) -> dict:
    """One optimizer step over a batch of rollouts ({"ids": LongTensor, "prompt_len": int}).
    All response tokens carry equal weight. The gradient is scaled up during backward
    because fp16 activations lose small gradients, and scaled back before the step."""
    n_tok = sum(max(0, r["ids"].numel() - r["prompt_len"]) for r in rollouts)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for r in rollouts:
        s, _ = sequence_loss(student, teacher, r["ids"], r["prompt_len"], kind, scale=scaler_value / max(1, n_tok))
        total += s
    finite = True
    for p in params:
        if p.grad is not None:
            p.grad.div_(scaler_value)
            finite &= bool(torch.isfinite(p.grad).all())
    if not finite or not math.isfinite(total):
        return {"loss": total / max(1, n_tok), "tokens": n_tok, "skipped": True, "grad_norm": float("nan")}
    norm = torch.nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    set_weight_cache(student, False)
    return {"loss": total / max(1, n_tok), "tokens": n_tok, "skipped": False, "grad_norm": float(norm)}


def state_to_save(model) -> Dict[str, torch.Tensor]:
    """Only the trained tensors (theta and RMSNorm gains), in fp32."""
    return {name: p.detach().float().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_trained(model, state: Dict[str, torch.Tensor]) -> None:
    """Call after trainable_parameters(), which makes the norm gains fp32."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, v in state.items():
            params[name].copy_(v)
    set_weight_cache(model, False)


def rollout(student, tok, prompts: List[str], max_new: int, cfg: dict, seed: int, eos: set,
            deadline: Optional[float] = None) -> Optional[List[dict]]:
    """Sample one response per prompt from the current student, with cached dense weights.
    Returns None if the deadline passed before all of them finished."""
    set_checkpointing(student, False)
    got = {}
    set_weight_cache(student, True)
    reqs = [dict(key=i, prompt=p, max_new=max_new) for i, p in enumerate(prompts)]
    bs = cfg["gen_batch"]
    while True:
        todo = [r for r in reqs if r["key"] not in got]
        if not todo or (deadline and time.time() > deadline):
            break
        try:
            L.generate_continuous(student, tok, todo, cfg["temperature"], cfg["top_p"], bs, seed + len(got),
                                  lambda r: got.__setitem__(r["key"], r), eos_ids=eos, deadline=deadline,
                                  log=lambda *_: None)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs //= 2
            torch.cuda.empty_cache()
            print("out of memory in rollout: batch size ->", bs, flush=True)
    set_weight_cache(student, False)
    if len(got) < len(prompts):
        return None
    out = []
    for i, p in enumerate(prompts):
        p_ids = tok(p, add_special_tokens=False).input_ids
        ids = got[i]["token_ids"]
        if got[i]["finish_reason"] == "stop":
            ids = ids + [tok.eos_token_id]          # so the decision to stop is distilled too
        out.append({"ids": torch.tensor(p_ids + ids), "prompt_len": len(p_ids),
                    "finish_reason": got[i]["finish_reason"]})
    return out


# A round = generate `buffer` rollouts, then `updates` optimizer steps, each on its own share of them.
CFG = dict(
    rounds=100, hours=8.0,                   # stop at whichever comes first; hours is per session
    buffer=32, updates=8,
    lr_theta=1e-3, lr_norm=1e-5, clip=1.0,
    what="scales+norms", kind="dkl",
    max_new_schedule=((0, 2048), (25, 4096), (50, 8192)),      # (from round, max response tokens)
    temperature=1.0, top_p=1.0, gen_batch=16, seed=0, save_every=1,
    target_tokens=None,                      # stop once this many response tokens were trained on
)
_FREE_ON_RESUME = ("rounds", "hours", "gen_batch", "save_every", "target_tokens")


def train(student, teacher, tok, prompts: List[str], out_path: str, cfg: Optional[dict] = None,
          eos_ids: Optional[set] = None, log: Callable = print, deadline: Optional[float] = None,
          on_round: Optional[Callable] = None) -> List[dict]:
    """Roll out with the current student, distill on those tokens, repeat.
    Resumes from out_path if it exists. Returns one history entry per round.
    `eos_ids`: all end-of-turn ids of the model (e1_run.eos_ids), besides the tokenizer's own.
    `deadline` (time.time value): no round starts that is unlikely to end before it, and rollouts
    still running at it are dropped. `on_round(history, student)` runs after each saved round."""
    unknown = set(cfg or {}) - set(CFG)
    assert not unknown, f"unknown settings: {unknown}"
    cfg = {**CFG, **(cfg or {})}
    assert 1 <= cfg["updates"] <= cfg["buffer"], (cfg["updates"], cfg["buffer"])
    student.eval()
    teacher.eval()
    params = trainable_parameters(student, cfg["what"])
    groups = [{"params": [p for p in params if p.dim() == 2], "lr": cfg["lr_theta"]},
              {"params": [p for p in params if p.dim() == 1], "lr": cfg["lr_norm"]}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    fixed = json.dumps({k: v for k, v in cfg.items() if k not in _FREE_ON_RESUME}, sort_keys=True)
    step0, hist = 0, []
    if os.path.exists(out_path):
        ck = torch.load(out_path, map_location="cpu")
        assert ck["cfg"] == fixed, f"{out_path} was made with other settings: {ck['cfg']} != {fixed}"
        load_trained(student, ck["params"])
        opt.load_state_dict(ck["opt"])
        step0, hist = ck["step"], ck["history"]
        log(f"resumed at round {step0}")

    def save(step):
        torch.save({"params": state_to_save(student), "opt": opt.state_dict(), "step": step, "history": hist,
                    "cfg": fixed}, out_path + ".tmp")
        os.replace(out_path + ".tmp", out_path)

    scaler = 2.0 ** 12 if next(teacher.parameters()).dtype == torch.float16 else 1.0
    order = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
    n_buf = cfg["buffer"]
    step = saved = step0
    t0 = time.time()
    last = 0.0                                                      # length of the previous round
    while step < cfg["rounds"] and time.time() - t0 <= cfg["hours"] * 3600:
        if cfg["target_tokens"] and sum(h["tokens"] for h in hist) >= cfg["target_tokens"]:
            break
        r0 = time.time()
        if deadline and r0 + 1.3 * last > deadline:
            log("time budget: not starting another round")
            break
        max_new = [m for s, m in cfg["max_new_schedule"] if step >= s][-1]
        take = [prompts[order[(step * n_buf + i) % len(order)]] for i in range(n_buf)]
        rollouts = rollout(student, tok, take, max_new, cfg, cfg["seed"] + step, set(eos_ids or ()), deadline)
        if rollouts is None:
            log("time budget: unfinished round dropped")
            break
        r1 = time.time()
        shuffle = torch.randperm(n_buf, generator=torch.Generator().manual_seed(cfg["seed"] * 1000003 + step)).tolist()
        set_checkpointing(student, True)
        infos = [train_step(student, teacher, params, opt, [rollouts[j] for j in shuffle[u::cfg["updates"]]],
                            cfg["kind"], scaler, cfg["clip"]) for u in range(cfg["updates"])]
        set_checkpointing(student, False)
        step += 1
        done = [i for i in infos if not i["skipped"]]
        n_tok = sum(i["tokens"] for i in infos)
        last = time.time() - r0
        info = dict(step=step, max_new=max_new, seconds=time.time() - t0, gen_seconds=r1 - r0,
                    train_seconds=time.time() - r1, tokens=n_tok,
                    loss=sum(i["loss"] * i["tokens"] for i in done) / max(1, sum(i["tokens"] for i in done)),
                    updates=len(done), skipped=len(infos) - len(done),
                    grad_norm=sum(i["grad_norm"] for i in done) / len(done) if done else float("nan"),
                    loop_frac=sum(r["finish_reason"] == "loop_stop" for r in rollouts) / n_buf,
                    cut_frac=sum(r["finish_reason"] == "length" for r in rollouts) / n_buf)
        hist.append(info)
        log(info)
        if step % cfg["save_every"] == 0:
            save(step)
            saved = step
        if on_round:
            on_round(hist, student)
    if step != saved:                        # the time budget ran out between two saves
        save(step)
    return hist
