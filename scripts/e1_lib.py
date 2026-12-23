"""E1 library: pure-PyTorch fake quantization (RTN, GPTQ, randomized-Hadamard GPTQ,
Lloyd-Max 2-bit scalar), reasoning evaluation helpers and diagnostics.

Topic B, experiment E1 ("init viability"): does incoherence processing make a scalar
INT2 g128 model usable for long chain-of-thought reasoning, before any training?

Design notes
- Everything is fake quantization: each linear weight is replaced by its dequantized
  fp16 value W_eff. With rotation, W_eff = U Q V^T is stored in the ORIGINAL basis, so
  the model stays a normal HF model whose outputs equal those
  of a deployment that applies online Hadamard transforms around an INT2 GEMM.
- All quantization math runs in fp32; the model itself runs in fp16 (T4 has no bf16).
- No third-party quantization package is used (they are often unmaintained); only
  torch, transformers and datasets.

Bits accounting (asymmetric INT b, group g, fp16 scale + b-bit integer zero):
  bpw = b + (16 + b) / g   -> INT2 g128 = 2.14 bpw, INT3 g128 = 3.15 bpw.
For the Lloyd-Max (symmetric) grid: bpw = b + 16 / g.
"""
from __future__ import annotations

import hashlib
import bisect
import inspect
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def name_seed(base: int, name: str) -> int:
    """Deterministic per-layer seed from a base seed and a module name."""
    h = hashlib.sha256(f"{base}:{name}".encode()).hexdigest()
    return int(h[:8], 16)


# ----------------------------------------------------------------------------
# Randomized block-Hadamard transforms
#   V = diag(s) * blockdiag(Hb, ..., Hb), Hb = Sylvester Hadamard / sqrt(b)
#   V is orthogonal; it has a fast O(n log b) kernel (FWHT per block) at inference.
# ----------------------------------------------------------------------------

_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def sylvester_hadamard(b: int, device) -> torch.Tensor:
    key = (b, str(device))
    if key not in _HAD_CACHE:
        assert b & (b - 1) == 0 and b > 0, "block size must be a power of 2"
        h = torch.ones(1, 1, device=device)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HAD_CACHE[key] = h / math.sqrt(b)
    return _HAD_CACHE[key]


def hadamard_block_size(n: int, max_block: int) -> int:
    """Largest power of two dividing n, capped at max_block."""
    b = 1
    while n % (b * 2) == 0 and b * 2 <= max_block:
        b *= 2
    return b


@dataclass
class RHT:
    """Randomized block-Hadamard transform on a dimension of size n."""
    n: int
    block: int
    signs: torch.Tensor  # (n,) of +-1, fp32

    @staticmethod
    def make(n: int, max_block: int, seed: int, device) -> "RHT":
        g = torch.Generator(device="cpu").manual_seed(seed)
        s = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)
        return RHT(n=n, block=hadamard_block_size(n, max_block), signs=s)

    def _blockmul(self, M: torch.Tensor) -> torch.Tensor:
        # M: (r, n) -> M @ blockdiag(Hb); Hb is symmetric.
        r = M.shape[0]
        Hb = sylvester_hadamard(self.block, M.device)
        return (M.reshape(r, self.n // self.block, self.block) @ Hb).reshape(r, self.n)

    def right(self, M: torch.Tensor) -> torch.Tensor:
        """M @ V."""
        return self._blockmul(M * self.signs)

    def right_T(self, M: torch.Tensor) -> torch.Tensor:
        """M @ V^T."""
        return self._blockmul(M) * self.signs


def rotate_hessian(H: torch.Tensor, rin: RHT) -> torch.Tensor:
    """V^T H V for symmetric H."""
    A = rin.right(H)          # H V
    return rin.right(A.t())   # (H V)^T V = V^T H V


# ----------------------------------------------------------------------------
# Scalar quantizers (per row, per group)
# ----------------------------------------------------------------------------

# Lloyd-Max 4-level quantizer for a unit Gaussian (MSE-optimal 2-bit scalar levels).
LLOYD_MAX_2BIT = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104])


@dataclass
class QSpec:
    bits: int = 2
    group_size: int = 128
    kind: str = "uniform"      # "uniform" (asymmetric INT) or "lloydmax" (symmetric 4-level, bits=2 only)
    mse_clip: bool = True       # search a shrink factor for the range (GPTQ "mse" option)
    clip_grid: int = 20
    clip_maxshrink: float = 0.75

    def bpw(self) -> float:
        if self.kind == "uniform":
            return self.bits + (16 + self.bits) / self.group_size
        return self.bits + 16 / self.group_size


def _uniform_params(x: torch.Tensor, spec: QSpec) -> Tuple[torch.Tensor, torch.Tensor]:
    """x: (rows, g). Returns scale, zero of shape (rows, 1); zero is an integer in [0, maxq]."""
    maxq = 2 ** spec.bits - 1
    xmin = x.min(dim=1, keepdim=True).values.clamp(max=0)
    xmax = x.max(dim=1, keepdim=True).values.clamp(min=0)
    tie = (xmin == 0) & (xmax == 0)
    xmin[tie], xmax[tie] = -1, 1

    def params(lo, hi):
        scale = (hi - lo) / maxq
        zero = torch.round(-lo / scale).clamp(0, maxq)
        return scale, zero

    best_s, best_z = params(xmin, xmax)
    if spec.mse_clip:
        best_err = torch.full_like(xmin, float("inf"))
        for i in range(spec.clip_grid):
            p = 1 - spec.clip_maxshrink * i / max(1, spec.clip_grid - 1)
            s, z = params(p * xmin, p * xmax)
            q = s * (torch.clamp(torch.round(x / s) + z, 0, maxq) - z)
            err = ((q - x) ** 2).sum(1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
            best_z = torch.where(better, z, best_z)
    return best_s, best_z


def _lloyd_params(x: torch.Tensor, spec: QSpec) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group scale for the Lloyd-Max grid; zero is unused (returned as 0)."""
    levels = LLOYD_MAX_2BIT.to(x.device)
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)
    best_s = rms.clone()
    best_err = torch.full_like(rms, float("inf"))
    for c in torch.linspace(0.6, 1.4, spec.clip_grid if spec.mse_clip else 1):
        s = rms * c if spec.mse_clip else rms
        idx = torch.argmin((x.unsqueeze(-1) / s.unsqueeze(-1) - levels).abs(), dim=-1)
        q = levels[idx] * s
        err = ((q - x) ** 2).sum(1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    return best_s, torch.zeros_like(best_s)


def find_params(x: torch.Tensor, spec: QSpec):
    return _uniform_params(x, spec) if spec.kind == "uniform" else _lloyd_params(x, spec)


def quantize(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, spec: QSpec) -> torch.Tensor:
    """Fake-quantize x (rows, k) with per-row scale/zero of shape (rows, 1)."""
    if spec.kind == "uniform":
        maxq = 2 ** spec.bits - 1
        return scale * (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero)
    levels = LLOYD_MAX_2BIT.to(x.device)
    idx = torch.argmin((x.unsqueeze(-1) / scale.unsqueeze(-1) - levels).abs(), dim=-1)
    return levels[idx] * scale


def rtn_quantize(W: torch.Tensor, spec: QSpec, params_out: Optional[list] = None) -> torch.Tensor:
    """Round-to-nearest per group (no Hessian). params_out receives (scale, zero) per group, in column order."""
    rows, cols = W.shape
    g = spec.group_size if spec.group_size > 0 else cols
    Q = torch.empty_like(W)
    for c in range(0, cols, g):
        s, z = find_params(W[:, c:c + g], spec)
        Q[:, c:c + g] = quantize(W[:, c:c + g], s, z, spec)
        if params_out is not None:
            params_out.append((s, z))
    return Q


# ----------------------------------------------------------------------------
# GPTQ (Frantar et al.), compact re-implementation
# ----------------------------------------------------------------------------

def gptq_quantize(W: torch.Tensor, H: torch.Tensor, spec: QSpec, act_order: bool = True,
                  damp: float = 0.01, block: int = 128,
                  params_out: Optional[list] = None) -> Tuple[torch.Tensor, float]:
    """Return (dequantized Q, proxy loss). W: (rows, cols) fp32, H: (cols, cols) fp32.

    With act_order, groups are 'static': group parameters are fit on the original column
    order before the error-feedback pass, so the stored format keeps contiguous groups
    (same as gptqmodel's static_groups). Without act_order, parameters are fit on the
    error-updated weights when each group is reached (standard GPTQ).
    params_out receives the (scale, zero) actually used, one per group, in column order.
    """
    W = W.clone().float()
    H = H.clone().float()
    rows, cols = W.shape
    g = spec.group_size if spec.group_size > 0 else cols

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    static = None
    if act_order:
        static = [find_params(W[:, c:c + g], spec) for c in range(0, cols, g)]
        if params_out is not None:
            params_out.extend(static)
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)

    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=H.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    loss = torch.zeros((), device=W.device)
    cur = None
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]
            if act_order:
                orig = int(perm[col])
                cur = static[orig // g]
            elif col % g == 0:
                ahead = torch.cat([W1[:, i:], W[:, i2:]], dim=1)[:, :g]
                cur = find_params(ahead, spec)
                if params_out is not None:
                    params_out.append(cur)
            q = quantize(w.unsqueeze(1), cur[0], cur[1], spec).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / d
            loss += ((w - q) ** 2 / d ** 2).sum() / 2
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    if act_order:
        Q = Q[:, invperm]
    return Q, float(loss)


# ----------------------------------------------------------------------------
# Layer-wise driver for HF decoder-only models (Qwen2/Qwen3/Llama layout)
# ----------------------------------------------------------------------------

LINEAR_NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


@dataclass
class ArmConfig:
    name: str
    method: str = "gptq"           # "fp16" | "rtn" | "gptq"
    spec: QSpec = field(default_factory=QSpec)
    rotate: str = "none"           # "none" | "in" | "both"
    max_hadamard_block: int = 512
    act_order: bool = True         # as pre-registered (static groups); "@noact" arms turn it off
    rot_seed: int = 0
    pin_bits: int = 3              # bits for pinned (protected) linears
    pinned: List[str] = field(default_factory=list)   # full module names kept at pin_bits


def _get_layers(model):
    return model.model.layers


@torch.no_grad()
def capture_layer0_inputs(model, calib: torch.Tensor, device) -> Tuple[torch.Tensor, dict]:
    """Run embeddings and capture hidden states + kwargs entering layer 0.

    calib: (n, seqlen) token ids. Returns inps (n, seqlen, hidden) fp16 on device and the
    keyword arguments (position embeddings, masks) that layer 0 received.
    """
    layers = _get_layers(model)
    cache = {"inps": [], "kwargs": None}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def __getattr__(self, name):
            # newer transformers read attributes such as `attention_type` from each layer
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.m, name)

        def forward(self, hidden_states, *args, **kwargs):
            cache["inps"].append(hidden_states.detach())
            if cache["kwargs"] is None:
                cache["kwargs"] = {k: v for k, v in kwargs.items()}
            raise ValueError("caught")

    layers[0] = Catcher(layers[0])
    for i in range(calib.shape[0]):
        try:
            model(calib[i:i + 1].to(device), use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].m
    kwargs = cache["kwargs"] or {}
    kwargs.pop("past_key_value", None)
    kwargs.pop("past_key_values", None)
    kwargs["use_cache"] = False
    return torch.cat(cache["inps"], 0), kwargs


def _layer_forward(layer, x, kwargs):
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def quantize_model(model, calib: torch.Tensor, arm: ArmConfig, device, log: Callable = print,
                   collect: Optional[dict] = None) -> dict:
    """Sequential layer-wise fake quantization in place. Returns stats (bits, losses, time).

    If `collect` is a dict it is filled, per quantized linear, with the stored form in the
    rotated basis: {"codes": int8 (rows, cols), centred (code - zero); "scale": fp32
    (rows, n_groups); "rin", "rout": RHT or None}. Uniform grids only.
    """
    t0 = time.time()
    stats = {"arm": arm.name, "layers": [], "n_params_q": 0, "n_bits_q": 0.0}
    if arm.method == "fp16":
        stats["seconds"] = 0.0
        return stats

    model.config.use_cache = False
    layers = _get_layers(model)
    need_h = arm.method == "gptq"
    inps, kwargs = capture_layer0_inputs(model, calib, device) if need_h else (None, None)

    for li, layer in enumerate(layers):
        mods = {n: layer.get_submodule(n) for n in LINEAR_NAMES}
        Hs: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {}
        handles = []
        if need_h:
            def make_hook(n):
                def hook(mod, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    k = x.shape[0]
                    if n not in Hs:
                        Hs[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                        counts[n] = 0
                    Hs[n] *= counts[n] / (counts[n] + k)
                    counts[n] += k
                    x = x * math.sqrt(2 / counts[n])
                    Hs[n] += x.t() @ x
                return hook
            for n, m in mods.items():
                handles.append(m.register_forward_hook(make_hook(n)))
            for i in range(inps.shape[0]):
                _layer_forward(layer, inps[i:i + 1], kwargs)
            for h in handles:
                h.remove()

        for n, m in mods.items():
            full = f"model.layers.{li}.{n}"
            spec = arm.spec
            if full in arm.pinned:
                spec = QSpec(bits=arm.pin_bits, group_size=arm.spec.group_size, kind="uniform",
                             mse_clip=arm.spec.mse_clip)
            W = m.weight.data.float()
            rows, cols = W.shape
            sd = name_seed(arm.rot_seed, full)
            rin = RHT.make(cols, arm.max_hadamard_block, sd, W.device) if arm.rotate in ("in", "both") else None
            rout = RHT.make(rows, arm.max_hadamard_block, sd + 1, W.device) if arm.rotate == "both" else None

            Wr = W
            if rout is not None:   # U^T W with U = diag(s_o) Bo -> Bo (s_o * W)
                Wr = rout._blockmul((rout.signs.unsqueeze(1) * Wr).t()).t()
            if rin is not None:    # (.) V
                Wr = rin.right(Wr)

            params = None
            if collect is not None:
                if spec.kind != "uniform":
                    raise ValueError("collect needs integer codes: uniform grids only")
                params = []
            if arm.method == "rtn":
                Qr, loss = rtn_quantize(Wr, spec, params_out=params), float("nan")
            else:
                H = Hs[n]
                if rin is not None:
                    H = rotate_hessian(H, rin)
                Qr, loss = gptq_quantize(Wr, H, spec, act_order=arm.act_order, params_out=params)
            if collect is not None:
                scale = torch.cat([s for s, _ in params], 1)
                g = spec.group_size if spec.group_size > 0 else cols
                codes = torch.round(Qr / scale.repeat_interleave(g, dim=1)[:, :cols])
                collect[full] = {"codes": codes.to(torch.int8), "scale": scale, "rin": rin, "rout": rout}

            Weff = Qr
            if rin is not None:    # (.) V^T
                Weff = rin.right_T(Weff)
            if rout is not None:   # U (.) = diag(s_o) Bo (.)
                Weff = rout.signs.unsqueeze(1) * rout._blockmul(Weff.t()).t()
            m.weight.data = Weff.to(m.weight.dtype)
            stats["n_params_q"] += W.numel()
            stats["n_bits_q"] += W.numel() * spec.bpw()
            stats["layers"].append({"name": full, "bits": spec.bits, "loss": loss,
                                    "rel_err": float(((Weff - W) ** 2).sum() / (W ** 2).sum())})
        del Hs
        if need_h:
            for i in range(inps.shape[0]):
                inps[i:i + 1] = _layer_forward(layer, inps[i:i + 1], kwargs)
        if li % 4 == 0:
            log(f"[{arm.name}] layer {li} done, {time.time() - t0:.0f}s")
        torch.cuda.empty_cache()

    stats["avg_bpw_linear"] = stats["n_bits_q"] / max(1, stats["n_params_q"])
    stats["seconds"] = time.time() - t0
    return stats


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def build_prompt(tok, problem: str) -> str:
    msgs = [{"role": "user", "content": problem + PROMPT_SUFFIX}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_calibration(tok, source: str, n: int, seqlen: int, seed: int,
                     self_traces: Optional[List[str]] = None) -> torch.Tensor:
    """Return (n, seqlen) token ids of reasoning text.

    source="openr1": R1-generated traces from open-r1/OpenR1-Math-220k (prompt + trace).
    source="self":   traces generated by the FP model itself (pass self_traces as full texts).
    source="wikitext": WikiText-2 train (generic baseline calibration).
    """
    from datasets import load_dataset
    rng = random.Random(seed)
    out: List[torch.Tensor] = []
    if source == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
        for _ in range(n):
            i = rng.randint(0, ids.numel() - seqlen - 1)
            out.append(ids[i:i + seqlen])
        return torch.stack(out)

    texts: List[str] = []
    if source == "self":
        assert self_traces, "self_traces required for source='self'"
        texts = list(self_traces)
    elif source == "openr1":
        try:
            ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
        except Exception:
            ds = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)
        for ex in ds:
            gen = None
            if isinstance(ex.get("generations"), list) and ex["generations"]:
                gen = ex["generations"][0]
            gen = gen or ex.get("solution")
            if not gen:
                continue
            prompt = build_prompt(tok, ex["problem"])
            if prompt.rstrip().endswith("<think>") and gen.lstrip().startswith("<think>"):
                gen = gen.lstrip()[len("<think>"):].lstrip("\n")   # template already opened it
            texts.append(prompt + gen)
            if len(texts) >= 4 * n:
                break
    else:
        raise ValueError(source)

    rng.shuffle(texts)
    buf: List[int] = []
    for t in texts:
        buf.extend(tok(t, add_special_tokens=False).input_ids)
        while len(buf) >= seqlen and len(out) < n:
            out.append(torch.tensor(buf[:seqlen]))
            buf = buf[seqlen:]
        if len(out) >= n:
            break
    assert len(out) == n, f"only {len(out)} calibration windows built"
    return torch.stack(out)


def load_openr1_problems(n: int, skip: int) -> List[str]:
    """Problems from OpenR1-Math-220k after skipping the first `skip` (calibration uses the start)."""
    from datasets import load_dataset
    try:
        ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    except Exception:
        ds = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < skip:
            continue
        out.append(ex["problem"])
        if len(out) >= n:
            break
    return out


def load_math500_subset(n: int, seed: int) -> List[dict]:
    """Stratified (by level) fixed subset of MATH-500."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [dict(r) for r in ds]
    if n >= len(rows):
        return rows
    rng = random.Random(seed)
    by_level: Dict[str, List[dict]] = {}
    for r in rows:
        by_level.setdefault(str(r.get("level")), []).append(r)
    out = []
    for lvl, items in sorted(by_level.items()):
        k = round(n * len(items) / len(rows))
        rng.shuffle(items)
        out.extend(items[:k])
    rng.shuffle(out)
    return out[:n]


def load_gsm8k_subset(n: int, seed: int) -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
             "unique_id": f"gsm8k-{i}"} for i, r in enumerate(ds)]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


# ----------------------------------------------------------------------------
# Answer extraction and checking
# ----------------------------------------------------------------------------

def last_boxed(text: str) -> Optional[str]:
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def _norm(s: str) -> str:
    s = s.strip().strip("$").strip()
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
                 ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\%", ""), ("%", ""), ("\\text{", "{"), ("\\mbox{", "{"), (" ", "")]:
        s = s.replace(a, b)
    s = re.sub(r"\{(\w)\}", r"\1", s)
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def answers_match(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    try:  # Hugging Face math-verify if installed
        from math_verify import parse, verify
        g = parse("$" + gold + "$")
        p = parse("$" + pred + "$")
        if g and p and verify(g, p):
            return True
    except Exception:
        pass
    a, b = _norm(pred), _norm(gold)
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def has_loop(token_ids: List[int], n: int = 20, window: int = 1024, min_count: int = 4) -> bool:
    """2606.02011-style loop detector: some n-gram occurs >= min_count times within a window."""
    if len(token_ids) < n * min_count:
        return False
    pos: Dict[Tuple[int, ...], List[int]] = {}
    for i in range(len(token_ids) - n + 1):
        g = tuple(token_ids[i:i + n])
        lst = pos.setdefault(g, [])
        lst.append(i)
        if len(lst) >= min_count and lst[-1] - lst[-min_count] <= window:
            return True
    return False


def score_generation(text: str, token_ids: List[int], finish_reason: str, gold: str) -> dict:
    closed = "</think>" in text
    pred = last_boxed(text.split("</think>")[-1]) if closed else None
    lenient = pred if pred is not None else last_boxed(text)
    return {
        "correct": bool(answers_match(pred, gold)),
        "correct_lenient": bool(answers_match(lenient, gold)),
        "pred": pred,
        "think_closed": closed,
        "terminated": bool(closed and pred is not None and finish_reason == "stop"),
        "truncated": finish_reason != "stop",
        "loop": has_loop(token_ids),
        "n_tokens": len(token_ids),
    }


# ----------------------------------------------------------------------------
# Generation: sampling with continuous batching on a DynamicCache.
# Finished rows are dropped and new prompts are merged in, so one long (often
# looping) trace does not hold a whole batch hostage. Tested against HF greedy
# decoding in scripts/tests/test_e1_cpu.py.
# ----------------------------------------------------------------------------

def _out_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


def _cache_tensors(cache) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "layers"):                                   # transformers >= 4.54
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _take_cache(kv):
    """Move tensors from the list into a DynamicCache (the list is emptied as we go)."""
    from transformers import DynamicCache
    c = DynamicCache()
    for i in range(len(kv)):
        c.update(kv[i][0], kv[i][1], i)
        kv[i] = None
    return c


def _index_cache(kv, idx, cut: int = 0):
    for i, (k, v) in enumerate(kv):
        kv[i] = (k[idx][:, :, cut:], v[idx][:, :, cut:])


def _left_pad(kv, mask, length):
    """Pad cache (B, heads, T, d) and mask (B, T) on the left to `length` time steps."""
    pad = length - mask.shape[1]
    if pad == 0:
        return kv, mask
    F = torch.nn.functional
    for i, (k, v) in enumerate(kv):
        kv[i] = (F.pad(k, (0, 0, pad, 0)), F.pad(v, (0, 0, pad, 0)))
    return kv, F.pad(mask, (pad, 0))


def sample_logits(logits: torch.Tensor, temperature: float, top_p: float,
                  generator: Optional[torch.Generator]) -> torch.Tensor:
    """logits (B, V) -> token ids (B,). temperature <= 0 means greedy."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, -1)
    sp, si = probs.sort(-1, descending=True)
    keep = sp.cumsum(-1) - sp < top_p          # smallest set whose mass reaches top_p
    sp = sp * keep
    pick = torch.multinomial(sp, 1, generator=generator)
    return si.gather(-1, pick).squeeze(1)


def is_hard_loop(ids: List[int]) -> bool:
    """Strict online stop rule: a 20-gram seen >= 10 times within the last 2048 tokens."""
    return has_loop(ids[-2048:], n=20, window=2048, min_count=10)


@torch.no_grad()
def generate_continuous(model, tok, requests: List[dict], temperature: float, top_p: float,
                        batch_size: int, seed: int, on_finish: Callable[[dict], None],
                        eos_ids: Optional[set] = None, loop_stop: bool = True,
                        deadline: Optional[float] = None, log: Callable = print) -> int:
    """requests: {"key": any, "prompt": str, "max_new": int}. on_finish receives
    {"key", "text", "token_ids", "finish_reason"} as soon as each sequence ends.
    Returns the number of requests finished (less than len(requests) if the deadline hit)."""
    device = next(model.parameters()).device
    # transformers renamed the cache argument in 5.x; use whichever this version takes
    cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    params = inspect.signature(model.forward).parameters
    last_only = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
    eos_ids = set(eos_ids or [])
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
    queue = [dict(r, ids=tok(r["prompt"], add_special_tokens=False).input_ids) for r in requests]
    rows: List[dict] = []
    kv, mask, last = None, None, None
    done, step, t0, n_tok = 0, 0, time.time(), 0

    def finish(r, reason):
        nonlocal done
        done += 1
        on_finish({"key": r["key"], "text": tok.decode(r["out"], skip_special_tokens=False),
                   "token_ids": r["out"], "finish_reason": reason})

    def accept(r, t) -> bool:
        """Append token t to row r; return False if the row is finished."""
        if t in eos_ids:
            finish(r, "stop")
            return False
        r["out"].append(t)
        if len(r["out"]) >= r["max_new"]:
            finish(r, "length")
            return False
        if loop_stop and len(r["out"]) % 256 == 0 and is_hard_loop(r["out"]):
            finish(r, "loop_stop")
            return False
        return True

    while queue or rows:
        if deadline is not None and time.time() > deadline:
            log(f"  deadline reached with {done}/{len(requests)} finished")
            break
        # refill when a quarter of the slots are free (prefill is the expensive step)
        free = batch_size - len(rows)
        if queue and (not rows or free >= max(1, batch_size // 4)):
            new, queue = queue[:free], queue[free:]
            width = max(len(r["ids"]) for r in new)
            x = torch.zeros(len(new), width, dtype=torch.long)
            m = torch.zeros(len(new), width, dtype=torch.long)
            for i, r in enumerate(new):
                x[i, width - len(r["ids"]):] = torch.tensor(r["ids"])
                m[i, width - len(r["ids"]):] = 1
                r["out"] = []
            x, m = x.to(device), m.to(device)
            pos = (m.cumsum(-1) - 1).clamp(min=0)
            out = model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=True, **last_only)
            nkv = _cache_tensors(_out_cache(out))
            first = sample_logits(out.logits[:, -1], temperature, top_p, gen)
            del out
            keep = [i for i, (r, t) in enumerate(zip(new, first.tolist())) if accept(r, t)]
            if keep:
                idx = torch.tensor(keep, device=device)
                _index_cache(nkv, idx)
                nm, nl = m[idx], first[idx]
                if rows:
                    length = max(mask.shape[1], nm.shape[1])
                    kv, mask = _left_pad(kv, mask, length)
                    nkv, nm = _left_pad(nkv, nm, length)
                    for i in range(len(kv)):
                        kv[i] = (torch.cat([kv[i][0], nkv[i][0]]), torch.cat([kv[i][1], nkv[i][1]]))
                        nkv[i] = None
                    mask, last = torch.cat([mask, nm]), torch.cat([last, nl])
                else:
                    kv, mask, last = nkv, nm, nl
                rows += [new[i] for i in keep]
            if not rows:
                continue

        # one decode step for all active rows
        mask = torch.nn.functional.pad(mask, (0, 1), value=1)
        pos = mask.sum(-1, keepdim=True) - 1
        out = model(input_ids=last.unsqueeze(1), attention_mask=mask, position_ids=pos,
                    use_cache=True, **{cache_arg: _take_cache(kv)})
        kv = _cache_tensors(_out_cache(out))
        last = sample_logits(out.logits[:, -1], temperature, top_p, gen)
        del out
        keep = [i for i, (r, t) in enumerate(zip(rows, last.tolist())) if accept(r, t)]
        n_tok += len(rows)
        step += 1
        if len(keep) < len(rows):
            rows = [rows[i] for i in keep]
            if rows:
                idx = torch.tensor(keep, device=device)
                mask, last = mask[idx], last[idx]
                cut = int(mask.argmax(-1).min())          # drop columns that are padding for everyone
                mask = mask[:, cut:]
                _index_cache(kv, idx, cut)
            else:
                kv = mask = last = None
        if step % 500 == 0:
            log(f"  step {step}: {done}/{len(requests)} done, {n_tok / (time.time() - t0):.0f} tok/s")
    return done


# ----------------------------------------------------------------------------
# Perplexity and teacher-forced KL diagnostics
# ----------------------------------------------------------------------------

@torch.no_grad()
def wikitext_ppl(model, tok, seqlen: int = 2048, max_windows: int = 40) -> float:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    model.config.use_cache = False
    nll, cnt = 0.0, 0
    for w in range(min(max_windows, ids.numel() // seqlen)):
        x = ids[w * seqlen:(w + 1) * seqlen].unsqueeze(0).to(model.device)
        logits = model(x).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum")
        if not torch.isfinite(loss):
            return float("nan")
        nll += float(loss)
        cnt += seqlen - 1
    return math.exp(nll / cnt)


def _chunked_logprobs(model, s: torch.Tensor, chunk: int = 512):
    """Yield (start, log_softmax logits) chunks without materialising seq x vocab at once."""
    h = model.model(s.unsqueeze(0).to(model.device), use_cache=False).last_hidden_state[0]
    for c in range(0, h.shape[0], chunk):
        yield c, torch.log_softmax(model.lm_head(h[c:c + chunk]).float(), -1)


@torch.no_grad()
def teacher_topk(model, seqs: List[torch.Tensor], k: int = 64) -> List[dict]:
    """Cache the teacher's top-k log-probs per position for each sequence (cheap storage)."""
    model.config.use_cache = False
    cache = []
    for s in seqs:
        idx, lps, tails, ents = [], [], [], []
        for _, lp in _chunked_logprobs(model, s):
            top = lp.topk(k, dim=-1)
            p = top.values.exp()
            tail = (1 - p.sum(-1)).clamp(min=1e-8)
            ent = -(p * top.values).sum(-1) - tail * tail.log()   # top-k + tail-bucket entropy
            idx.append(top.indices.cpu()); lps.append(top.values.half().cpu())
            tails.append(tail.cpu()); ents.append(ent.cpu())
        cache.append({"idx": torch.cat(idx), "lp": torch.cat(lps), "tail": torch.cat(tails),
                      "entropy": torch.cat(ents)})
    return cache


@torch.no_grad()
def student_kl(model, seqs: List[torch.Tensor], tcache: List[dict], masks: Dict[str, List[torch.Tensor]]) -> dict:
    """Teacher-forced KL(teacher || student) on the teacher's top-k support plus one tail
    bucket, averaged over the positions of each mask."""
    model.config.use_cache = False
    sums = {m: 0.0 for m in masks}
    cnts = {m: 0 for m in masks}
    for j, s in enumerate(seqs):
        tc = tcache[j]
        for c, lq in _chunked_logprobs(model, s):
            e = c + lq.shape[0]
            idx = tc["idx"][c:e].to(lq.device)
            lp = tc["lp"][c:e].float().to(lq.device)
            lq_top = lq.gather(-1, idx)
            tail_p = tc["tail"][c:e].to(lq.device)
            tail_q = (1 - lq_top.exp().sum(-1)).clamp(min=1e-8)
            kl = (lp.exp() * (lp - lq_top)).sum(-1) + tail_p * (tail_p.log() - tail_q.log())
            for m, mlist in masks.items():
                mk = mlist[j][c:e].to(kl.device)
                if mk.any():
                    sums[m] += float(kl[mk].sum())
                    cnts[m] += int(mk.sum())
    return {f"kl_{m}": sums[m] / max(1, cnts[m]) for m in masks}


def boxed_positions(tok, ids: List[int]) -> List[int]:
    """Indices of the tokens at which a "\\boxed" starts, whatever way it was tokenized."""
    text, starts = "", []
    for i in ids:
        starts.append(len(text))
        text += tok.decode([i], skip_special_tokens=False)
    out, at = [], text.find("\\boxed")
    while at >= 0:
        out.append(bisect.bisect_right(starts, at) - 1)
        at = text.find("\\boxed", at + 1)
    return out


def position_masks(tok, seqs: List[torch.Tensor], tcache: List[dict], prompt_lens: List[int],
                   ent_quantile: float = 0.9, pre_think: int = 16) -> Dict[str, List[torch.Tensor]]:
    """Masks over positions whose NEXT token is scored: all response tokens; top-entropy
    ('fork') positions; 'termination' positions (the pre_think tokens up to and including
    </think>, plus the tokens of the boxed answer)."""
    end_think = tok.convert_tokens_to_ids("</think>")
    allm, fork, term = [], [], []
    for s, tc, pl in zip(seqs, tcache, prompt_lens):
        n = s.numel()
        a = torch.zeros(n, dtype=torch.bool)
        a[max(0, pl - 1):n - 1] = True   # position t predicts token t+1
        e = tc["entropy"].clone()
        thr = torch.quantile(e[a], ent_quantile) if a.any() else float("inf")
        f = a & (e >= thr)
        t = torch.zeros(n, dtype=torch.bool)
        ids = s.tolist()
        if isinstance(end_think, int) and end_think in ids:
            p = ids.index(end_think)
            t[max(pl - 1, p - pre_think - 1):p] = True
        for q in boxed_positions(tok, ids):
            t[max(0, q - 1):min(n - 1, q + 12)] = True
        allm.append(a)
        fork.append(f)
        term.append((t & a) | f)
    return {"all": allm, "fork": fork, "term": term}


# ----------------------------------------------------------------------------
# Sensitivity scoring for termination-aware pinning (E1b)
# ----------------------------------------------------------------------------

@torch.no_grad()
def linear_sensitivity(model, seqs, tcache, masks, spec: QSpec, rotate: str, max_block: int,
                       rot_seed: int, log: Callable = print) -> List[dict]:
    """For each linear, quantize only it (rotated RTN, no Hessian) and measure KL increase."""
    rows = []
    layers = _get_layers(model)
    for li, layer in enumerate(layers):
        for n in LINEAR_NAMES:
            m = layer.get_submodule(n)
            full = f"model.layers.{li}.{n}"
            W0 = m.weight.data.clone()
            W = W0.float()
            sd = name_seed(rot_seed, full)
            rin = RHT.make(W.shape[1], max_block, sd, W.device) if rotate in ("in", "both") else None
            rout = RHT.make(W.shape[0], max_block, sd + 1, W.device) if rotate == "both" else None
            Wr = W
            if rout is not None:
                Wr = rout._blockmul((rout.signs.unsqueeze(1) * Wr).t()).t()
            if rin is not None:
                Wr = rin.right(Wr)
            Q = rtn_quantize(Wr, spec)
            if rin is not None:
                Q = rin.right_T(Q)
            if rout is not None:
                Q = rout.signs.unsqueeze(1) * rout._blockmul(Q.t()).t()
            m.weight.data = Q.to(W0.dtype)
            kl = student_kl(model, seqs, tcache, masks)
            m.weight.data = W0
            rows.append({"name": full, "numel": W0.numel(), **kl})
        log(f"  sensitivity layer {li} done")
    return rows


def choose_pins(rows: List[dict], key: str, frac: float) -> List[str]:
    """Greedy knapsack: highest KL-per-parameter first until frac of linear params is pinned."""
    total = sum(r["numel"] for r in rows)
    order = sorted(rows, key=lambda r: -r[key] / r["numel"])
    chosen, used = [], 0
    for r in order:
        if used + r["numel"] > frac * total:
            continue
        chosen.append(r["name"])
        used += r["numel"]
    return chosen


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def per_problem_acc(records: List[dict]) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for r in records:
        acc.setdefault(r["unique_id"], []).append(float(r["correct"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def paired_bootstrap(a: Dict[str, float], b: Dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean(b - a) over shared problems with a percentile 95% CI (problems resampled)."""
    keys = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in keys]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = [d[rng.randrange(len(d))] for _ in d]
        means.append(sum(s) / len(s))
    means.sort()
    return {"n": len(d), "mean_diff": sum(d) / len(d),
            "ci95": [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]}


def summarize(records: List[dict]) -> dict:
    n = max(1, len(records))
    return {
        "n": len(records),
        "accuracy": sum(r["correct"] for r in records) / n,
        "terminated": sum(r["terminated"] for r in records) / n,
        "truncated": sum(r["truncated"] for r in records) / n,
        "loop_rate": sum(r["loop"] for r in records) / n,
        "mean_tokens": sum(r["n_tokens"] for r in records) / n,
        "mean_tokens_correct": (sum(r["n_tokens"] for r in records if r["correct"]) /
                                max(1, sum(r["correct"] for r in records))),
    }


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))
