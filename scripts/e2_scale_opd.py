"""E2 core: on-policy distillation that trains only group scales and RMSNorm gains.

The student keeps frozen integer codes. Each quantized linear computes what a
deployment would: rotate the input, multiply by scale * code, rotate the output back.
The only trainable tensors are the per-group scales and the RMSNorm gains, held in
fp32 while the model runs in fp16.

Loss per response token: teacher vs student next-token distributions, with the
candidate-wise Dynamic KL of OnQ (arXiv 2610.29378, eq. 3 and appendix A.3) over the
union of both top-k sets plus one residual bucket. "fkl" and "rkl" are also available.

The lm_head is not quantized and not trained, so teacher and student share it.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import e1_lib as L


class ScaleLinear(nn.Module):
    """y = U (S * C) V^T x with frozen centred codes C and trainable group scales S."""

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, group: int,
                 rin: Optional[L.RHT], rout: Optional[L.RHT], dtype: torch.dtype):
        super().__init__()
        self.register_buffer("codes", codes.to(torch.int8))        # (out, in), rotated basis
        self.scale = nn.Parameter(scale.float())                   # (out, n_groups)
        self.group, self.rin, self.rout, self.dtype = group, rin, rout, dtype

    def weight_rotated(self) -> torch.Tensor:
        cols = self.codes.shape[1]
        s = self.scale.to(self.dtype).repeat_interleave(self.group, dim=1)[:, :cols]
        return s * self.codes.to(self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        h = x.reshape(-1, x.shape[-1])
        if self.rin is not None:                                   # x V, in fp32 against fp16 overflow
            h = self.rin.right(h.float()).to(self.dtype)
        y = nn.functional.linear(h, self.weight_rotated())
        if self.rout is not None:                                  # y U^T = (U y')^T
            y = (self.rout.signs * self.rout._blockmul(y.float())).to(self.dtype)
        return y.reshape(*shape, y.shape[-1])

    @torch.no_grad()
    def dense_weight(self) -> torch.Tensor:
        """W_eff in the original basis (for tests and export)."""
        w = self.weight_rotated().float()
        if self.rin is not None:
            w = self.rin.right_T(w)
        if self.rout is not None:
            w = self.rout.signs.unsqueeze(1) * self.rout._blockmul(w.t()).t()
        return w


def build_student(model, calib: torch.Tensor, arm: L.ArmConfig, device, log: Callable = print) -> dict:
    """Quantize `model` in place with E1's quantizer, then swap each linear for a ScaleLinear."""
    collect: Dict[str, dict] = {}
    stats = L.quantize_model(model, calib, arm, device, log=log, collect=collect)
    for name, c in collect.items():
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        old = getattr(parent, child)
        if old.bias is not None:
            mod = _BiasedScaleLinear(c, arm.spec.group_size, old.bias, old.weight.dtype)
        else:
            mod = ScaleLinear(c["codes"], c["scale"], arm.spec.group_size, c["rin"], c["rout"], old.weight.dtype)
        setattr(parent, child, mod.to(device))
    return stats


class _BiasedScaleLinear(ScaleLinear):
    """Qwen2 q/k/v projections carry a bias, which stays fp16 and frozen."""

    def __init__(self, c: dict, group: int, bias: torch.Tensor, dtype: torch.dtype):
        super().__init__(c["codes"], c["scale"], group, c["rin"], c["rout"], dtype)
        self.register_buffer("bias", bias.detach().clone())

    def forward(self, x):
        return super().forward(x) + self.bias


def trainable_parameters(model, what: str = "scales+norms") -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    out = []
    for m in model.modules():
        if isinstance(m, ScaleLinear) and "scales" in what:
            m.scale.requires_grad_(True)
            out.append(m.scale)
        elif "norms" in what and type(m).__name__.endswith("RMSNorm"):
            m.weight.data = m.weight.data.float()
            m.weight.requires_grad_(True)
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
    with torch.no_grad():
        th = teacher.model(x, use_cache=False).last_hidden_state[0, start:start + n]
    sh = student.model(x, use_cache=False).last_hidden_state[0, start:start + n]
    head = student.lm_head
    leaf = sh.detach().requires_grad_(backward)                   # backprop the head chunk by chunk
    total = 0.0
    for c in range(0, n, chunk):
        with torch.no_grad():
            t_logits = head(th[c:c + chunk])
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
    return {"loss": total / max(1, n_tok), "tokens": n_tok, "skipped": False, "grad_norm": float(norm)}


def state_to_save(model) -> Dict[str, torch.Tensor]:
    """Only the trained tensors (small enough to commit to the repo in fp16)."""
    out = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            out[name] = p.detach().half().cpu()
    return out


def load_trained(model, state: Dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for name, v in state.items():
        params[name].data.copy_(v.float())


def train(student, teacher, tok, prompts: List[str], out_path: str, *, hours: float, steps: int,
          batch: int = 16, lr_scale: float = 1e-4, lr_norm: float = 1e-5, what: str = "scales+norms",
          kind: str = "dkl", max_new_schedule=((0, 2048), (50, 4096), (100, 8192)), temperature: float = 1.0,
          seed: int = 0, gen_batch: int = 16, save_every: int = 10, log: Callable = print) -> List[dict]:
    """Roll out with the current student, distill on those tokens, repeat until `steps` or `hours`.
    Resumes from out_path if it exists."""
    import os
    params = trainable_parameters(student, what)
    scales = [p for p in params if p.dim() == 2]
    norms = [p for p in params if p.dim() == 1]
    opt = torch.optim.AdamW([{"params": scales, "lr": lr_scale}, {"params": norms, "lr": lr_norm}],
                            weight_decay=0.0)
    step0, hist = 0, []
    if os.path.exists(out_path):
        ck = torch.load(out_path, map_location="cpu")
        load_trained(student, ck["params"])
        step0, hist = ck["step"], ck["history"]
        log(f"resumed at step {step0}")
    scaler = 2.0 ** 12 if next(teacher.parameters()).dtype == torch.float16 else 1.0
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(prompts), generator=g).tolist()
    t0 = time.time()
    for step in range(step0, steps):
        if time.time() - t0 > hours * 3600:
            break
        max_new = [m for s, m in max_new_schedule if step >= s][-1]
        take = [prompts[order[(step * batch + i) % len(order)]] for i in range(batch)]
        set_checkpointing(student, False)
        got = {}
        L.generate_continuous(student, tok, [dict(key=i, prompt=p, max_new=max_new) for i, p in enumerate(take)],
                              temperature, 1.0, gen_batch, seed + step,
                              lambda r: got.__setitem__(r["key"], r), log=lambda *_: None)
        rollouts = []
        for i, p in enumerate(take):
            p_ids = tok(p, add_special_tokens=False).input_ids
            rollouts.append({"ids": torch.tensor(p_ids + got[i]["token_ids"]), "prompt_len": len(p_ids)})
        set_checkpointing(student, True)
        info = train_step(student, teacher, params, opt, rollouts, kind, scaler)
        set_checkpointing(student, False)
        info.update(step=step + 1, max_new=max_new, seconds=time.time() - t0,
                    loop_frac=sum(got[i]["finish_reason"] == "loop_stop" for i in got) / len(got),
                    cut_frac=sum(got[i]["finish_reason"] == "length" for i in got) / len(got))
        hist.append(info)
        log(info)
        if (step + 1) % save_every == 0 or step + 1 == steps:
            torch.save({"params": state_to_save(student), "step": step + 1, "history": hist}, out_path + ".tmp")
            os.replace(out_path + ".tmp", out_path)
    set_checkpointing(student, False)
    return hist
