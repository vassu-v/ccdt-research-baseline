"""E1: does low-bit PTQ erase an RL update and pull the child back toward its parent?

Self-contained library for the E1 diagnostic (topic A). Designed for a free Kaggle/Colab T4
(16 GB VRAM, fp16, no bf16) and ~13-30 GB RAM. Everything is fake quantization: weights are
quantized and immediately dequantized back to fp16/fp32, so accuracy effects are measured
without special kernels.

Parts
-----
1. Quantizers: RTN INT-b (asymmetric min-max, per group), MXFP4, NVFP4, a noise-matched control
   (uniform noise with the same per-group error variance as RTN), and a minimal GPTQ in pure
   PyTorch (no act-order, damp 0.01, block size = group size).
2. Weight-level delta statistics, streamed tensor by tensor from safetensors (CPU or GPU),
   including the permuted-delta control and the dither "transmission" check.
3. Trace generation from the FP RL child (HF generate) and calibration data (WikiText-2).
4. Teacher-forced recording: for every generated position store the RL model's top-K token ids,
   and for each model variant the log-probs on those ids + tail mass, exact entropy, argmax.
5. Metrics: delta survival S, reversion coefficient rho, flip-to-parent share at disagreement
   positions, entropy changes, the secondary R index, all with trace-level bootstrap CIs.

Metric definitions are in topic/EXPERIMENTS.md, section 1.3. All functions are importable from the
notebook (notebooks/E1_reversion_diagnostic.ipynb) and there is a small CLI at the bottom.

Nothing here downloads data unless you call it. No package is installed by this file.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
@dataclass
class E1Config:
    # Pair (see topic/MODELS.md). Pin revisions for real runs.
    parent_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    child_id: str = "agentica-org/DeepScaleR-1.5B-Preview"
    parent_revision: Optional[str] = None
    child_revision: Optional[str] = None
    pair_name: str = "P1_r1distill_to_deepscaler"

    # Quantization
    group_size: int = 128
    weight_quantizers: Tuple[str, ...] = ("int8", "int4", "int3", "int2", "mxfp4", "nvfp4")
    tf_variants: Tuple[str, ...] = ("rtn_w4", "rtn_w3", "gptq_w4", "gptq_w3", "noise_w4", "noise_w3", "rtn_w8", "dither_w3",
                                    "gptqd_w3", "rtn_w3_inj", "gptq_w3_inj", "fp2")
    noise_seeds: Tuple[int, ...] = (0, 1, 2)
    gptq_seeds: Tuple[int, ...] = (0,)          # extra calibration draws, e.g. (0, 1, 2) for W3
    gptq_damp: float = 0.01
    dither_seeds: Tuple[int, ...] = tuple(range(19))   # A3 null band for RTN
    gptqd_seeds: Tuple[int, ...] = tuple(range(5))     # A3 null band for GPTQ (dithered GPTQ)
    inject_keep: float = 0.75                          # A3 positive control: share of the RL update kept
    time_budget_h: float = 0.0                         # 0 = none; else stop cleanly and resume later
    calib_traces_n: int = 64                           # A6: held-out problems traced for gptqt calibration
    accept_code_hash: str = ""                         # resume records written by exactly this older code
    null_scale: Dict[str, float] = field(default_factory=dict)   # A3 T2: dither amplitude, e.g. {"gptq_w3": 1.2}
    code_hash: str = field(default_factory=lambda: hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12])

    # Calibration (generic text by default; set calib_source="traces" for RL-trace calibration)
    calib_source: str = "wikitext2"             # or "traces" (held-out RL traces; RAC/RECAP-style)
    calib_traces_path: Optional[str] = None     # JSONL of held-out traces when calib_source="traces"
    calib_n: int = 64
    calib_len: int = 1024

    # Traces
    n_traces: int = 64
    trace_seed: int = 0
    max_new_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    gen_batch_size: int = 8
    prompt_suffix: str = " Let's think step by step and output the final answer within \\boxed{}."

    # Teacher forcing / storage
    topk: int = 256                             # EXPERIMENTS.md 1.3: top-256 + tail
    lm_head_chunk: int = 512

    # Runtime
    dtype: str = "float16"                      # T4: float16 (auto fallback to float32 on NaN)
    out_dir: str = "results/e1"
    bootstrap: int = 10000

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------
# 1. Quantizers (all return dequantized weights; INT/FP4 also return integer codes for masking)
# ----------------------------------------------------------------------------------------------
def _groups(W: torch.Tensor, group: int) -> torch.Tensor:
    out, inp = W.shape
    assert inp % group == 0, f"in_features {inp} not divisible by group {group}"
    return W.reshape(out, inp // group, group)


def minmax_params(Wg: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric min-max scale/zero over the last dim (GPTQ convention: range includes 0)."""
    qmax = 2 ** bits - 1
    wmin = Wg.amin(dim=-1, keepdim=True).clamp(max=0)
    wmax = Wg.amax(dim=-1, keepdim=True).clamp(min=0)
    scale = (wmax - wmin).clamp(min=1e-10) / qmax
    zero = torch.round(-wmin / scale)
    return scale, zero


def rtn_int(W: torch.Tensor, bits: int, group: int = 128):
    """Round-to-nearest INT-b, per group of `group` input columns.

    Returns (dequantized W, codes (int16), step s broadcast to W's shape)."""
    Wf = W.float()
    Wg = _groups(Wf, group)
    scale, zero = minmax_params(Wg, bits)
    codes = torch.clamp(torch.round(Wg / scale) + zero, 0, 2 ** bits - 1)
    deq = (codes - zero) * scale
    step = scale.expand_as(Wg)
    return deq.reshape_as(Wf), codes.to(torch.int16).reshape(W.shape), step.reshape_as(Wf)


def noise_matched(W: torch.Tensor, bits: int, group: int = 128, generator=None):
    """Control: W + U(-s/2, s/2) with s the RTN step of each group.

    Same error variance as RTN (s^2/12), unbiased, independent of the weights and of the delta."""
    Wf = W.float()
    _, _, step = rtn_int(Wf, bits, group)
    u = torch.rand(Wf.shape, generator=generator, device="cpu").to(Wf.device) - 0.5
    return Wf + u * step


def dither_rtn(W: torch.Tensor, bits: int, group: int = 128, generator=None, amp: float = 1.0):
    """Control: RTN on a randomly offset grid, Q(w) = s * (round(w/s + u) - u), u ~ U(-1/2, 1/2).

    Unbiased, same error variance as RTN (s^2/12), and the same flip statistics between parent and
    child when the same `generator` seed is used for both: Q(w+d) - Q(w) is a whole step with
    probability about |d|/s. This is the dither null of FINDINGS.md made explicit."""
    Wf = W.float()
    _, _, step = rtn_int(Wf, bits, group)
    step = step * amp
    u = torch.rand(Wf.shape, generator=generator, device="cpu").to(Wf.device) - 0.5
    return (torch.round(Wf / step + u) - u) * step


_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _round_to_fp4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Round |x| (already divided by the block scale) to the E2M1 grid. Returns (value, signed code)."""
    grid = _FP4_GRID.to(x.device, x.dtype)
    mids = (grid[1:] + grid[:-1]) / 2
    ax = x.abs().clamp(max=6.0)
    idx = torch.bucketize(ax, mids)            # ties go to the upper value; fine for a diagnostic
    val = grid[idx] * torch.sign(x)
    sgn = torch.ones_like(idx, dtype=torch.int16)
    sgn[x < 0] = -1
    code = idx.to(torch.int16) * sgn
    return val, code


def _fp4_local_step(ax_scaled: torch.Tensor) -> torch.Tensor:
    """Spacing of the E2M1 grid around |x| (in scaled units): 0.5 below 2, 1 below 4, else 2."""
    step = torch.full_like(ax_scaled, 2.0)
    step[ax_scaled < 4] = 1.0
    step[ax_scaled < 2] = 0.5
    return step


def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round positive values to FP8 E4M3 (3 mantissa bits, max 448). Uses torch's float8 dtype
    when available, else a manual frexp-based rounding (normal range only; fine for scales)."""
    x = x.clamp(max=448.0)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return x.to(torch.float8_e4m3fn).to(torch.float32)
        except (RuntimeError, TypeError):
            pass
    m, e = torch.frexp(x)                      # x = m * 2^e, m in [0.5, 1)
    m = torch.round(m * 16.0) / 16.0           # 1 implicit + 3 explicit mantissa bits
    return torch.ldexp(m, e)


def mxfp4(W: torch.Tensor, block: int = 32):
    """OCP MXFP4: E2M1 elements, shared power-of-two scale per 32 values."""
    Wf = W.float()
    Wg = _groups(Wf, block)
    amax = Wg.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    scale = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2.0)   # E2M1 emax = 2 (6 = 1.5 * 2^2)
    val, code = _round_to_fp4(Wg / scale)
    step = _fp4_local_step((Wg / scale).abs()) * scale
    return (val * scale).reshape_as(Wf), code.reshape(W.shape), step.reshape_as(Wf)


def nvfp4(W: torch.Tensor, block: int = 16):
    """NVFP4: E2M1 elements, FP8-E4M3 block scale per 16 values, FP32 per-tensor scale."""
    Wf = W.float()
    Wg = _groups(Wf, block)
    amax_t = Wf.abs().max().clamp(min=1e-30)
    gscale = amax_t / (6.0 * 448.0)
    amax_b = Wg.abs().amax(-1, keepdim=True)
    bscale = (amax_b / 6.0) / gscale
    bscale = _round_e4m3(bscale.clamp(min=1e-12))
    bscale = bscale.clamp(min=2.0 ** -9) * gscale
    val, code = _round_to_fp4(Wg / bscale)
    step = _fp4_local_step((Wg / bscale).abs()) * bscale
    return (val * bscale).reshape_as(Wf), code.reshape(W.shape), step.reshape_as(Wf)


def quantize_weight(W: torch.Tensor, name: str, group: int = 128):
    """Dispatch by name: int2/int3/int4/int8, mxfp4, nvfp4. Returns (deq, codes, step)."""
    if name.startswith("int"):
        return rtn_int(W, int(name[3:]), group)
    if name == "mxfp4":
        return mxfp4(W)
    if name == "nvfp4":
        return nvfp4(W)
    raise ValueError(name)


@torch.no_grad()
def gptq_quantize_weight(W: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128,
                         damp: float = 0.01, dither_gen=None, amp: float = 1.0) -> torch.Tensor:
    """Minimal GPTQ (Frantar et al.) for one linear layer, block size = group size.

    W: [out, in] weight; H: [in, in] (weighted) sum of x x^T over calibration tokens.
    Group scale/zero are computed from the error-updated weights at the start of each group,
    as in the reference implementation. Returns the dequantized weight (fp32)."""
    W = W.float().clone()
    H = H.float().clone()
    n = W.shape[1]
    qmax = 2 ** bits - 1
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H.diagonal().add_(damp * torch.mean(torch.diag(H)))
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, group):
        i2 = min(i1 + group, n)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zero = minmax_params(W1, bits)          # [out, 1]
        scale, zero = scale[:, 0], zero[:, 0]
        for i in range(i2 - i1):
            w = W1[:, i]
            d = Hinv1[i, i]
            if dither_gen is None:
                q = (torch.clamp(torch.round(w / scale) + zero, 0, qmax) - zero) * scale
            else:                                      # subtractive dither (A3 null), same u per seed
                u = torch.rand(w.shape, generator=dither_gen, device="cpu").to(w.device) - 0.5
                st = scale * amp
                q = (torch.round(w / st + u) - u) * st
                q = torch.maximum(torch.minimum(q, (qmax - zero) * scale + st), -zero * scale - st)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            E1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


# ----------------------------------------------------------------------------------------------
# 2. Weight-level statistics (streamed)
# ----------------------------------------------------------------------------------------------
LINEAR_RE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")
RATIO_BINS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, float("inf"))
W0_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, float("inf"))     # |parent weight| / step (exploratory, A2)


def snapshot(repo_id: str, revision: Optional[str] = None) -> str:
    if os.path.isdir(repo_id):
        return repo_id
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, revision=revision,
                             allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model", "*.txt"])


def tensor_index(path: str) -> Dict[str, str]:
    """Map tensor name -> safetensors file inside a local snapshot."""
    from safetensors import safe_open
    idx = {}
    for fn in sorted(os.listdir(path)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(path, fn), framework="pt") as f:
                for k in f.keys():
                    idx[k] = os.path.join(path, fn)
    return idx


def pin_revisions(cfg: "E1Config") -> None:
    """Resolve unpinned Hub ids to the commit hash actually downloaded, so config.json records it."""
    for side in ("parent", "child"):
        repo = getattr(cfg, f"{side}_id")
        if not os.path.isdir(repo) and getattr(cfg, f"{side}_revision") is None:
            setattr(cfg, f"{side}_revision", os.path.basename(snapshot(repo).rstrip("/")))


def check_resume(cfg: "E1Config") -> None:
    """Refuse to mix saved outputs with a config that would have produced different ones."""
    path = os.path.join(cfg.out_dir, "config.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        old = json.load(f)
    new = json.loads(json.dumps(asdict(cfg)))
    # seeds are part of each record's file name, so more can be added on resume
    skip = {"out_dir", "bootstrap", "gen_batch_size", "lm_head_chunk", "dtype", "tf_variants",
            "noise_seeds", "gptq_seeds", "dither_seeds", "gptqd_seeds", "null_scale",
            "calib_traces_n", "accept_code_hash", "time_budget_h"}
    if cfg.accept_code_hash and old.get("code_hash") == cfg.accept_code_hash:
        skip.add("code_hash")
    diff = sorted(k for k in new if k not in skip and k in old and old[k] != new[k])
    if diff:
        raise RuntimeError(f"{path} was written with different settings for {diff}; use a new out_dir")


def load_tensor(file: str, key: str) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(file, framework="pt") as f:
        return f.get_tensor(key)


@torch.no_grad()
def delta_retention_stats(Wp: torch.Tensor, Wr: torch.Tensor, qname: str, group: int,
                          gen: torch.Generator) -> Dict[str, float]:
    """All weight-level numbers for one matrix and one quantizer (+ permuted-delta and noise controls)."""
    d = Wr - Wp
    dd = (d * d).sum().clamp(min=1e-30)
    Qr, cr, step = quantize_weight(Wr, qname, group)
    Qp, cp, _ = quantize_weight(Wp, qname, group)
    if qname.startswith("int"):                      # grid level = code - zero point
        cr, cp = torch.round(Qr / step), torch.round(Qp / quantize_weight(Wp, qname, group)[2])
    e = Qr - Wp                                      # deployed child relative to FP parent
    out = {
        "delta_rel_norm": float(d.norm() / Wp.norm()),
        "frac_delta_zero": float((d == 0).float().mean()),
        "frac_substep": float((d.abs() < step / 2).float().mean()),
        "median_ratio": float((d.abs() / step).median()),
        "pi": float((e * d).sum() / dd),
        "cos": float(F.cosine_similarity(e.flatten(), d.flatten(), dim=0)),
        "mask_rate": float((cr == cp).float().mean()),
        "rtn_err_rel": float((Qr - Wr).norm() / d.norm().clamp(min=1e-30)),   # noise-to-delta ratio
    }
    changed = (cr != cp) & (d != 0)
    dq = Qr - Qp
    out["sign_agree_changed"] = float((torch.sign(dq[changed]) == torch.sign(d[changed])).float().mean()) if changed.any() else float("nan")
    # Dither check: per |d|/s bin, transmitted delta / true delta (1.0 = unbiased transmission)
    ratio = d.abs() / step
    for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:]):
        m = (ratio >= lo) & (ratio < hi) & (d != 0)
        key = f"transmit_{lo:g}_{hi:g}"
        out[key] = float((dq[m] * torch.sign(d[m])).sum() / d[m].abs().sum()) if m.any() else float("nan")
        out[f"frac_{lo:g}_{hi:g}"] = float(m.float().mean())
        out[f"absd_{lo:g}_{hi:g}"] = float(d[m].abs().sum())       # weight for pooling this bin over matrices
    # Exploratory (A2): delta transmitted relative to the *quantized* parent, T = <Q(W_R) - Q(W_P), d>/|d|^2,
    # split by parent weight size. Near-zero weights sit inside the zero cell, where the dither argument fails.
    out["T"] = float((dq * d).sum() / dd)
    w0 = Wp.abs() / step
    for lo, hi in zip(W0_BINS[:-1], W0_BINS[1:]):
        m = (w0 >= lo) & (w0 < hi)
        e2 = (d[m] * d[m]).sum()
        out[f"Tw0_{lo:g}_{hi:g}"] = float((dq[m] * d[m]).sum() / e2) if e2 > 0 else float("nan")
        out[f"dsq_w0_{lo:g}_{hi:g}"] = float(e2 / dd)
    if qname.startswith("int"):
        g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
        dq_dith = dither_rtn(Wr, int(qname[3:]), group, g1) - dither_rtn(Wp, int(qname[3:]), group, g2)
        out["dither_T"] = float((dq_dith * d).sum() / dd)
    # Control A: permuted delta (within each row) added to the parent
    perm = torch.rand(d.shape, generator=gen, device="cpu").to(d.device).argsort(dim=1)
    dperm = d.gather(1, perm)
    Qperm, cperm, _ = quantize_weight(Wp + dperm, qname, group)
    if qname.startswith("int"):
        cperm = torch.round(Qperm / quantize_weight(Wp + dperm, qname, group)[2])
    eperm = Qperm - Wp
    out["perm_pi"] = float((eperm * dperm).sum() / dd)
    out["perm_cos"] = float(F.cosine_similarity(eperm.flatten(), dperm.flatten(), dim=0))
    out["perm_mask_rate"] = float((cperm == cp).float().mean())
    # Control B: noise-matched (only defined for INT grids)
    if qname.startswith("int"):
        Qn = noise_matched(Wr, int(qname[3:]), group, generator=gen)
        en = Qn - Wp
        out["noise_pi"] = float((en * d).sum() / dd)
        out["noise_cos"] = float(F.cosine_similarity(en.flatten(), d.flatten(), dim=0))
    return out


def weight_level_analysis(cfg: E1Config, device: Optional[torch.device] = None,
                          layers: Optional[Iterable[int]] = None, log_every: int = 28) -> List[Dict]:
    """Stream every block linear of parent and child; return one row per (matrix, quantizer)."""
    device = device or get_device()
    pp = snapshot(cfg.parent_id, cfg.parent_revision)
    pc = snapshot(cfg.child_id, cfg.child_revision)
    ip, ic = tensor_index(pp), tensor_index(pc)
    keys = sorted(k for k in ic if LINEAR_RE.match(k) and k in ip)
    if layers is not None:
        keep = set(layers)
        keys = [k for k in keys if int(LINEAR_RE.match(k).group(1)) in keep]
    gen = torch.Generator(device="cpu").manual_seed(0)
    rows, t0 = [], time.time()
    for n, k in enumerate(keys):
        m = LINEAR_RE.match(k)
        Wp = load_tensor(ip[k], k).to(device, torch.float32)
        Wr = load_tensor(ic[k], k).to(device, torch.float32)
        assert Wp.shape == Wr.shape, k
        for q in cfg.weight_quantizers:
            r = delta_retention_stats(Wp, Wr, q, cfg.group_size, gen)
            r.update(layer=int(m.group(1)), module=m.group(3), quantizer=q, numel=Wp.numel(),
                     delta_sq=float(((Wr - Wp) ** 2).sum()))
            rows.append(r)
        del Wp, Wr
        if (n + 1) % log_every == 0:
            print(f"  weight stats {n + 1}/{len(keys)} matrices, {time.time() - t0:.0f}s")
    free_memory()
    return rows


def summarize_weight_rows(rows: List[Dict]) -> List[Dict]:
    """Delta-energy-weighted global summary per quantizer (pi and controls)."""
    out = []
    for q in sorted({r["quantizer"] for r in rows}):
        rs = [r for r in rows if r["quantizer"] == q]
        w = np.array([r["delta_sq"] for r in rs])
        def wavg(key):
            v = np.array([r.get(key, np.nan) for r in rs], dtype=float)
            ok = ~np.isnan(v)
            return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")
        def pooled(key, weight):
            """A per-bin ratio pooled with each matrix's own share of that bin (old rows: delta energy)."""
            v = np.array([r.get(key, np.nan) for r in rs], dtype=float)
            bw = [weight(r) for r in rs]
            bw = w if any(x is None for x in bw) else np.array(bw, dtype=float)
            ok = ~np.isnan(v) & ~np.isnan(bw)
            return float((v[ok] * bw[ok]).sum() / bw[ok].sum()) if bw[ok].sum() > 0 else float("nan")
        def navg(key):
            v = np.array([r.get(key, np.nan) for r in rs], dtype=float)
            nn_ = np.array([r["numel"] for r in rs], dtype=float)
            ok = ~np.isnan(v)
            return float((v[ok] * nn_[ok]).sum() / nn_[ok].sum()) if ok.any() else float("nan")
        row = {"quantizer": q, "pi": wavg("pi"), "perm_pi": wavg("perm_pi"), "noise_pi": wavg("noise_pi"),
               "cos": navg("cos"), "perm_cos": navg("perm_cos"), "noise_cos": navg("noise_cos"),
               "mask_rate": navg("mask_rate"), "perm_mask_rate": navg("perm_mask_rate"),
               "frac_substep": navg("frac_substep"), "frac_delta_zero": navg("frac_delta_zero")}
        for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:]):
            row[f"transmit_{lo:g}_{hi:g}"] = pooled(f"transmit_{lo:g}_{hi:g}", lambda r: r.get(f"absd_{lo:g}_{hi:g}"))
        row["T"], row["dither_T"] = wavg("T"), wavg("dither_T")
        for lo, hi in zip(W0_BINS[:-1], W0_BINS[1:]):
            row[f"Tw0_{lo:g}_{hi:g}"] = pooled(f"Tw0_{lo:g}_{hi:g}",
                                               lambda r: r["delta_sq"] * r.get(f"dsq_w0_{lo:g}_{hi:g}", np.nan))
            row[f"dsq_w0_{lo:g}_{hi:g}"] = wavg(f"dsq_w0_{lo:g}_{hi:g}")
        out.append(row)
    return out


# ----------------------------------------------------------------------------------------------
# 3. Models, traces, calibration data
# ----------------------------------------------------------------------------------------------
def load_model(repo_id: str, revision: Optional[str], dtype: str, device: torch.device):
    """Load a causal LM; check for non-finite logits in fp16 and fall back to fp32 if needed."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    tdtype = getattr(torch, dtype)
    kw = dict(revision=revision, low_cpu_mem_usage=True)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    # transformers >= 4.56 renamed torch_dtype -> dtype; older versions silently ignore `dtype`.
    kw["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = tdtype
    model = AutoModelForCausalLM.from_pretrained(repo_id, **kw)
    model.to(device).eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    with torch.no_grad():
        probe = tok("Compute 17 * 23. Let's think step by step.", return_tensors="pt").input_ids.to(device)
        ok = torch.isfinite(model(probe).logits).all().item()
    if not ok and tdtype != torch.float32:
        print(f"[warn] non-finite logits in {dtype} for {repo_id}; reloading in float32")
        del model
        free_memory()
        return load_model(repo_id, revision, "float32", device)
    return model, tok


def load_math500(n: int, seed: int) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [dict(problem_id=int(i), problem=ds[i]["problem"], answer=ds[i]["answer"]) for i in idx[:n]]


def build_prompt_ids(tok, problem: str, suffix: str) -> List[int]:
    msgs = [{"role": "user", "content": problem + suffix}]
    if getattr(tok, "chat_template", None):
        # transformers 5 returns a dict-like BatchEncoding unless return_dict=False
        return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False))
    return tok(problem + suffix).input_ids


def extract_boxed(text: str) -> Optional[str]:
    """Last \\boxed{...} content (brace-balanced). Approximate grading only."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def _norm_ans(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = s.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    return s


@torch.no_grad()
def generate_traces(model, tok, problems: List[Dict], cfg: E1Config) -> List[Dict]:
    """Sample one trace per problem from the FP model (left padding, batched)."""
    device = next(model.parameters()).device
    tok.padding_side = "left"
    set_seed(cfg.trace_seed)
    eos = tok.eos_token_id
    traces = []
    for b in range(0, len(problems), cfg.gen_batch_size):
        batch = problems[b:b + cfg.gen_batch_size]
        prompts = [build_prompt_ids(tok, p["problem"], cfg.prompt_suffix) for p in batch]
        L = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for r, p in enumerate(prompts):
            ids[r, L - len(p):] = torch.tensor(p)
            att[r, L - len(p):] = 1
        out = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), do_sample=True, top_k=0,
                             temperature=cfg.temperature, top_p=cfg.top_p,
                             max_new_tokens=cfg.max_new_tokens, pad_token_id=tok.pad_token_id,
                             use_cache=True)
        for r, p in enumerate(batch):
            gen = out[r, L:].tolist()
            capped = eos not in gen
            if not capped:
                gen = gen[:gen.index(eos) + 1]          # keep EOS: its probability is measured too
            text = tok.decode(gen, skip_special_tokens=True)
            correct = _norm_ans(extract_boxed(text)) == _norm_ans(p["answer"])
            traces.append(dict(problem_id=p["problem_id"], prompt_ids=prompts[r], gen_ids=gen,
                               capped=capped, correct_approx=bool(correct), n_gen=len(gen)))
        print(f"  traces {len(traces)}/{len(problems)}")
    tok.padding_side = "right"
    return traces


def save_jsonl(rows: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def calibration_ids(tok, cfg: E1Config, seed: int = 0, traces: Optional[List[Dict]] = None) -> List[torch.Tensor]:
    """cfg.calib_n windows of cfg.calib_len tokens from WikiText-2 train, or from RL traces."""
    rng = random.Random(seed)
    if cfg.calib_source == "traces":
        assert traces, "calib_source='traces' needs held-out traces"
        seqs = [torch.tensor(t["prompt_ids"] + t["gen_ids"]) for t in traces]
        # equal lengths are required: captured rotary/mask kwargs are reused for every sequence
        seqs = [s[:cfg.calib_len] for s in seqs if len(s) >= cfg.calib_len]
        rng.shuffle(seqs)
        return seqs[:cfg.calib_n]
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    starts = [rng.randrange(0, len(ids) - cfg.calib_len - 1) for _ in range(cfg.calib_n)]
    return [ids[s:s + cfg.calib_len].clone() for s in starts]


# ----------------------------------------------------------------------------------------------
# 4. Applying quantized weights to a loaded model (fake quant), and sequential GPTQ
# ----------------------------------------------------------------------------------------------
def block_linears(model) -> Dict[str, nn.Linear]:
    """name -> module for every block linear (q,k,v,o,gate,up,down)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and LINEAR_RE.match(name + ".weight"):
            out[name] = mod
    return out


def snapshot_weights(model) -> Dict[str, torch.Tensor]:
    """CPU copies of all block-linear weights (for restore)."""
    return {n: m.weight.detach().to("cpu", copy=True) for n, m in block_linears(model).items()}


@torch.no_grad()
def restore_weights(model, saved: Dict[str, torch.Tensor]) -> None:
    for n, m in block_linears(model).items():
        m.weight.copy_(saved[n].to(m.weight.device, m.weight.dtype))


@torch.no_grad()
def apply_rtn(model, saved: Dict[str, torch.Tensor], kind: str, bits: int, group: int, seed: int = 0,
              amp: float = 1.0) -> None:
    """kind = 'rtn', 'noise' (noise-matched control) or 'dither' (random-offset RTN control)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for n, m in block_linears(model).items():
        W = saved[n].to(m.weight.device, torch.float32)
        if kind == "rtn":
            Wq = rtn_int(W, bits, group)[0]
        elif kind == "noise":
            Wq = noise_matched(W, bits, group, gen)
        elif kind == "dither":
            Wq = dither_rtn(W, bits, group, gen, amp)
        else:
            raise ValueError(kind)
        m.weight.copy_(Wq.to(m.weight.dtype))


@torch.no_grad()
def apply_fp4(model, saved: Dict[str, torch.Tensor], fmt: str) -> None:
    for n, m in block_linears(model).items():
        W = saved[n].to(m.weight.device, torch.float32)
        m.weight.copy_(quantize_weight(W, fmt)[0].to(m.weight.dtype))


class _StopForward(Exception):
    pass


@torch.no_grad()
def gptq_quantize_model(model, calib: List[torch.Tensor], bits: int, group: int = 128,
                        damp: float = 0.01, token_weights: Optional[List[torch.Tensor]] = None,
                        parent_weights: Optional[Dict[str, torch.Tensor]] = None,
                        log: bool = True, dither_seed: Optional[int] = None, amp: float = 1.0) -> List[Dict]:
    """Sequential (block-by-block) GPTQ on a loaded HF decoder model, in place.

    Block inputs are produced by the already-quantized earlier blocks, as in the original GPTQ.
    token_weights (one 1-D tensor per calibration sequence) give a weighted Hessian
    H = sum_t w_t x_t x_t^T (the PAQ-a hook; None = uniform). If parent_weights (CPU tensors keyed
    like block_linears) are given, the activation-weighted delta retention
    pi_H = <Q - W_P, d>_H / <d, d>_H is returned per matrix."""
    device = next(model.parameters()).device
    layers = model.model.layers
    store = {"inps": [], "kw": None}

    def pre_hook(mod, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        store["inps"].append(x.detach())
        if store["kw"] is None:
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _StopForward

    h = layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    for ids in calib:
        try:
            model(input_ids=ids.unsqueeze(0).to(device), use_cache=False)
        except _StopForward:
            pass
    h.remove()
    # NOTE: kwargs captured at block 0 are reused for every block. For models that mix sliding and
    # full attention (Olmo-3) this is exact only while calib_len <= sliding_window (4096), where both
    # masks coincide. Qwen2 1.5B checkpoints here do not use sliding windows.
    kw = store["kw"]
    for k in ("past_key_value", "past_key_values"):
        if k in kw:
            kw[k] = None
    kw["use_cache"] = False
    inps = store["inps"]
    stats, t0 = [], time.time()
    lin_all = block_linears(model)
    dgen = None if dither_seed is None else torch.Generator(device="cpu").manual_seed(10000 + dither_seed)

    for li, layer in enumerate(layers):
        lins = {n: m for n, m in lin_all.items() if n.startswith(f"model.layers.{li}.")}
        Hs = {n: torch.zeros(m.in_features, m.in_features, device=device, dtype=torch.float32) for n, m in lins.items()}
        cur_w = {"w": None}

        def make_hook(name):
            def hook(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                if cur_w["w"] is not None:
                    x = x * cur_w["w"].to(x.device).reshape(-1, 1).sqrt()
                Hs[name].addmm_(x.t(), x)
            return hook

        hooks = [m.register_forward_hook(make_hook(n)) for n, m in lins.items()]
        for si, x in enumerate(inps):
            cur_w["w"] = None if token_weights is None else token_weights[si][: x.shape[1]]
            layer(x, **kw)
        for hk in hooks:
            hk.remove()
        cur_w["w"] = None

        for n, m in lins.items():
            W = m.weight.detach().float()
            Q = gptq_quantize_weight(W, Hs[n], bits, group, damp, dgen, amp)
            H_ = Hs[n]
            hdot = lambda A, B_: (A @ H_ * B_).sum()          # tr(A H B^T) without an out x out matrix
            row = {"name": n, "layer": li, "bits": bits,
                   "recon_err": float(hdot(Q - W, Q - W) / hdot(W, W).clamp(min=1e-30))}
            if parent_weights is not None and n in parent_weights:
                Wp = parent_weights[n].to(device, torch.float32)
                d = W - Wp
                dH = hdot(d, d).clamp(min=1e-30)
                row["pi_H"] = float(hdot(Q - Wp, d) / dH)
                row["pi"] = float(((Q - Wp) * d).sum() / (d * d).sum().clamp(min=1e-30))
                Qr = rtn_int(W, bits, group)[0]
                row["rtn_pi_H"] = float(hdot(Qr - Wp, d) / dH)
            m.weight.copy_(Q.to(m.weight.dtype))
            stats.append(row)
        del Hs
        inps = [(lambda o: o[0] if isinstance(o, (tuple, list)) else o)(layer(x, **kw)) for x in inps]
        if log and (li + 1) % 4 == 0:
            print(f"  GPTQ w{bits}: block {li + 1}/{len(layers)} ({time.time() - t0:.0f}s)")
    del inps
    free_memory()
    return stats


# ----------------------------------------------------------------------------------------------
# 5. Teacher-forced recording
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def teacher_forced_record(model, traces: List[Dict], topk: int, chunk: int,
                          ref_ids: Optional[List[torch.Tensor]] = None) -> Dict[str, list]:
    """For every trace, record on the generated positions:
    - ids  [T, K]   (only when ref_ids is None: this model defines the shared top-K support)
    - lpk  [T, K+1] log-probs on the shared ids + log tail mass (fp16)
    - ent  [T]      exact entropy over the full vocabulary (fp32)
    - am   [T]      exact argmax (int32)
    - nll  [T]      -log p(actual next token) (fp32)
    """
    device = next(model.parameters()).device
    rec = {"lpk": [], "ent": [], "am": [], "nll": []}
    if ref_ids is None:
        rec["ids"] = []
    for i, tr in enumerate(traces):
        ids = torch.tensor(tr["prompt_ids"] + tr["gen_ids"], device=device).unsqueeze(0)
        P, T = len(tr["prompt_ids"]), len(tr["gen_ids"])
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, P - 1:P - 1 + T]
        targets = ids[0, P:P + T]
        lpks, ents, ams, nlls, idss = [], [], [], [], []
        for c0 in range(0, T, chunk):
            hc = hidden[c0:c0 + chunk]
            lp = F.log_softmax(model.lm_head(hc).float(), dim=-1)
            if not torch.isfinite(lp.max(-1).values).all():
                raise RuntimeError("non-finite logits during teacher forcing (fp16 overflow?): "
                                   "set dtype='float32' and use a fresh out_dir")
            ents.append(-(lp.exp() * lp).sum(-1))
            ams.append(lp.argmax(-1).to(torch.int32))
            nlls.append(-lp.gather(-1, targets[c0:c0 + chunk].unsqueeze(-1)).squeeze(-1))
            if ref_ids is None:
                kid = lp.topk(topk, dim=-1).indices
                idss.append(kid.to(torch.int32))
            else:
                kid = ref_ids[i][c0:c0 + chunk].to(device).long()
            lk = lp.gather(-1, kid)
            lse = torch.logsumexp(lk, dim=-1, keepdim=True).clamp(max=0.0)
            tail = torch.log(-torch.expm1(lse).clamp(max=-1e-12)).clamp(min=-30.0)
            lpks.append(torch.cat([lk, tail], dim=-1).to(torch.float16))
            del lp
        rec["lpk"].append(torch.cat(lpks).cpu())
        rec["ent"].append(torch.cat(ents).cpu())
        rec["am"].append(torch.cat(ams).cpu())
        rec["nll"].append(torch.cat(nlls).cpu())
        if ref_ids is None:
            rec["ids"].append(torch.cat(idss).cpu())
        del hidden
    free_memory()
    return rec


def save_record(rec: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(rec, path + ".tmp")
    os.replace(path + ".tmp", path)      # atomic: resume never sees a half-written record


def load_record(path: str) -> Dict:
    return torch.load(path, map_location="cpu")


# ----------------------------------------------------------------------------------------------
# 6. Metrics
# ----------------------------------------------------------------------------------------------
def _logp(rec: Dict, i: int) -> torch.Tensor:
    return rec["lpk"][i].float()


def token_metrics(R: Dict, Pm: Dict, Q: Dict, QP: Optional[Dict], i: int) -> Dict[str, torch.Tensor]:
    """Per-token numerators/denominators for trace i (see EXPERIMENTS.md 1.3).

    R = FP RL child, Pm = FP parent, Q = quantized child variant, QP = same quantizer on parent."""
    lR, lP, lQ = _logp(R, i), _logp(Pm, i), _logp(Q, i)
    pi = lR.exp()
    pi = pi / pi.sum(-1, keepdim=True)

    def center(l):
        return l - (pi * l).sum(-1, keepdim=True)

    cR, cP, cQ = center(lR), center(lP), center(lQ)
    dRP = cP - cR                                   # direction from RL toward parent
    den = (pi * dRP * dRP).sum(-1)
    out = {
        "den": den,
        "rho_num": (pi * (cQ - cR) * dRP).sum(-1),
        "kl_rp": (pi * (lR - lP)).sum(-1),
        "ent_R": R["ent"][i].float(), "ent_P": Pm["ent"][i].float(), "ent_Q": Q["ent"][i].float(),
        "am_R": R["am"][i], "am_P": Pm["am"][i], "am_Q": Q["am"][i],
        "nll_R": R["nll"][i].float(), "nll_Q": Q["nll"][i].float(),
    }
    # Secondary index R = KL(q||RL) / (KL(q||RL) + KL(q||P)) on the K+1 bins (q-weighted)
    qprob = lQ.exp()
    qprob = qprob / qprob.sum(-1, keepdim=True)
    out["kl_qR"] = (qprob * (lQ - lR)).sum(-1)
    out["kl_qP"] = (qprob * (lQ - lP)).sum(-1)
    if QP is not None:
        cQP = center(_logp(QP, i))
        out["S_num"] = (pi * (cQ - cQP) * (cR - cP)).sum(-1)
    return out


def _bootstrap_ratio(num: np.ndarray, den: np.ndarray, B: int, seed: int = 0) -> Tuple[float, float, float]:
    """Mean over traces of the per-trace ratio num/den, with a trace-level bootstrap 95% CI (plan 1.3).

    Traces with den = 0 (no positions in the bucket) are left out."""
    ok = den > 1e-30
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    return _bootstrap_mean(num[ok] / den[ok], B, seed)


def _bootstrap_mean(r: np.ndarray, B: int, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    boots = r[rng.integers(0, len(r), size=(B, len(r)))].mean(1)
    return float(r.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _bootstrap_paired_diff(n1, d1, n2, d2, B: int, seed: int = 0):
    """Same, for the per-trace difference of two ratios on the same traces."""
    ok = (d1 > 1e-30) & (d2 > 1e-30)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    return _bootstrap_mean(n1[ok] / d1[ok] - n2[ok] / d2[ok], B, seed)


def entropy_deciles(R: Dict) -> np.ndarray:
    allent = torch.cat(R["ent"]).float().numpy()
    return np.quantile(allent, np.linspace(0, 1, 11))


def variant_summary(R: Dict, Pm: Dict, Q: Dict, QP: Optional[Dict], B: int,
                    ent_edges: np.ndarray, kl_edges: np.ndarray) -> Dict:
    """Per-trace sums -> pooled estimates with bootstrap CIs, overall and by bucket."""
    n_tr = len(R["lpk"])
    buckets = {"all": None, "disagree": "dis"}
    for b in range(10):
        buckets[f"ent_d{b}"] = ("ent", b)
        buckets[f"kl_d{b}"] = ("kl", b)
    sums = {k: {"rho_num": [], "S_num": [], "den": [], "dH_Q": [], "dH_P": [], "cnt": [],
                "keep": [], "toP": [], "other": [], "klqR": [], "klqP": [], "dnll": []} for k in buckets}
    for i in range(n_tr):
        tm = token_metrics(R, Pm, Q, QP, i)
        ent = tm["ent_R"].numpy()
        kl = tm["kl_rp"].numpy()
        dis = (tm["am_R"] != tm["am_P"]).numpy()
        for k, spec in buckets.items():
            if spec is None:
                m = np.ones_like(ent, dtype=bool)
            elif spec == "dis":
                m = dis
            elif spec[0] == "ent":
                m = (ent >= ent_edges[spec[1]]) & (ent <= ent_edges[spec[1] + 1])
            else:
                m = (kl >= kl_edges[spec[1]]) & (kl <= kl_edges[spec[1] + 1])
            mt = torch.from_numpy(m)
            s = sums[k]
            s["rho_num"].append(float(tm["rho_num"][mt].sum()))
            s["S_num"].append(float(tm["S_num"][mt].sum()) if "S_num" in tm else np.nan)
            s["den"].append(float(tm["den"][mt].sum()))
            s["dH_Q"].append(float((tm["ent_Q"] - tm["ent_R"])[mt].sum()))
            s["dH_P"].append(float((tm["ent_P"] - tm["ent_R"])[mt].sum()))
            s["cnt"].append(float(m.sum()))
            s["klqR"].append(float(tm["kl_qR"][mt].sum()))
            s["klqP"].append(float(tm["kl_qP"][mt].sum()))
            s["dnll"].append(float((tm["nll_Q"] - tm["nll_R"])[mt].sum()))
            dm = mt & torch.from_numpy(dis)
            amR, amP, amQ = tm["am_R"][dm], tm["am_P"][dm], tm["am_Q"][dm]
            s["keep"].append(float((amQ == amR).sum()))
            s["toP"].append(float((amQ == amP).sum()))
            s["other"].append(float(((amQ != amR) & (amQ != amP)).sum()))
    res = {}
    for k, s in sums.items():
        a = {kk: np.array(v, dtype=float) for kk, v in s.items()}
        if a["cnt"].sum() == 0:
            continue
        res[k] = _stats_from_sums(a, B)
    return res


def _stats_from_sums(a: Dict[str, np.ndarray], B: int) -> Dict:
    """Pooled estimates and trace-bootstrap CIs from per-trace sums."""
    r = {"n_tokens": int(a["cnt"].sum())}
    r["rho"] = _bootstrap_ratio(a["rho_num"], a["den"], B)
    if not np.isnan(a["S_num"]).any():
        r["S"] = _bootstrap_ratio(a["S_num"], a["den"], B)
    r["dH_Q"] = _bootstrap_ratio(a["dH_Q"], a["cnt"], B)
    r["dH_P"] = float(a["dH_P"].sum() / a["cnt"].sum())
    r["R_index"] = _bootstrap_ratio(a["klqR"], a["klqR"] + a["klqP"], B)
    r["dNLL"] = _bootstrap_ratio(a["dnll"], a["cnt"], B)
    flipped = a["toP"] + a["other"]
    if flipped.sum() > 0:
        r["flip_rate"] = _bootstrap_ratio(flipped, a["keep"] + flipped, B)
        r["toP_share_of_flips"] = _bootstrap_ratio(a["toP"], flipped, B)
    r["_sums"] = {kk: v.tolist() for kk, v in a.items()}     # kept for paired comparisons
    return r


def parent_kl(Pm: Dict, QP: Dict) -> float:
    """Mean over traces of the per-token KL(FP parent || quantized parent) on the K+1 bins (A3 damage match)."""
    out = []
    for i in range(len(Pm["lpk"])):
        lP, lq = _logp(Pm, i), _logp(QP, i)
        p = lP.exp()
        p = p / p.sum(-1, keepdim=True)
        out.append(float((p * (lP - lq)).sum(-1).mean()))
    return float(np.mean(out))


def run_delta_cosine(cfg: E1Config) -> float:
    """cos of the delta as held in cfg.dtype with the stored delta, over the block linears (A3 sanity)."""
    ip = tensor_index(snapshot(cfg.parent_id, cfg.parent_revision))
    ic = tensor_index(snapshot(cfg.child_id, cfg.child_revision))
    ab = aa = bb = 0.0
    for k in ic:
        if LINEAR_RE.match(k) and k in ip:
            Wp, Wr = load_tensor(ip[k], k).float(), load_tensor(ic[k], k).float()
            a, b = (Wr.to(getattr(torch, cfg.dtype)).float() - Wp.to(getattr(torch, cfg.dtype)).float()).double(), (Wr - Wp).double()
            ab, aa, bb = ab + float((a * b).sum()), aa + float((a * a).sum()), bb + float((b * b).sum())
    return ab / max((aa * bb) ** 0.5, 1e-30)


def pool_seeds(summ: Dict[str, Dict], name: str, B: int) -> Optional[Dict]:
    """Average the per-trace sums of `name`_s0, `name`_s1, ... into one summary."""
    seeds = [v for k, v in summ.items() if re.fullmatch(re.escape(name) + r"(_x[\d.]+)?_s\d+", k)]
    if not seeds:
        return None
    if name in summ:        # GPTQ seed 0 is saved under the bare name
        seeds.append(summ[name])
    out = {}
    for b in seeds[0]:
        if not all(b in d for d in seeds):
            continue
        a = {kk: np.mean([np.array(d[b]["_sums"][kk], dtype=float) for d in seeds], axis=0)
             for kk in seeds[0][b]["_sums"]}
        out[b] = _stats_from_sums(a, B)
    return out


def paired_vs_control(sumA: Dict, sumC: Dict, key: str, B: int) -> Tuple[float, float, float]:
    """Paired (same traces) difference of pooled ratios: variant A minus control C."""
    a, c = sumA["_sums"], sumC["_sums"]
    if key == "rho":
        return _bootstrap_paired_diff(np.array(a["rho_num"]), np.array(a["den"]), np.array(c["rho_num"]), np.array(c["den"]), B)
    if key == "S":
        return _bootstrap_paired_diff(np.array(a["S_num"]), np.array(a["den"]), np.array(c["S_num"]), np.array(c["den"]), B)
    if key == "toP_share_of_flips":
        fa = np.array(a["toP"]) + np.array(a["other"])
        fc = np.array(c["toP"]) + np.array(c["other"])
        return _bootstrap_paired_diff(np.array(a["toP"]), fa, np.array(c["toP"]), fc, B)
    raise ValueError(key)


def sanity_gate(summ: Dict[str, Dict], delta_cos: Optional[float] = None) -> Dict:
    """EXPERIMENTS.md 1.5 and A3 (T6): INT8 S >= 0.95 and |rho| <= 0.02; a second FP pass of both models
    gives S = 1 and rho = 0 within 0.001; the run precision keeps the RL delta direction (cosine >= 0.99)."""
    missing = [v for v in ("rtn_w8", "fp2") if v not in summ]
    if missing:
        return {"ok": False, "reason": f"{missing} not run, so the gate cannot be checked"}
    a, f = summ["rtn_w8"]["all"], summ["fp2"]["all"]
    S, rho = a.get("S", (np.nan,))[0], a["rho"][0]
    fS, frho = f.get("S", (np.nan,))[0], f["rho"][0]
    ok = S >= 0.95 and abs(rho) <= 0.02 and abs(fS - 1) <= 0.001 and abs(frho) <= 0.001
    if delta_cos is not None:
        ok = ok and delta_cos >= 0.99
    return {"ok": bool(ok), "S_int8": S, "rho_int8": rho, "S_fp2": fS, "rho_fp2": frho, "delta_cos": delta_cos}


NULL_FOR = {"rtn_w3": "dither_w3", "gptq_w3": "gptqd_w3", "rtn_w4": "dither_w4", "gptq_w4": "gptqd_w4"}


# two-sided 95% Student t critical values for 1..30 degrees of freedom (avoids a scipy dependency)
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042)


def null_band(summ: Dict[str, Dict], name: str) -> Optional[Dict]:
    """A3 (T1): 95% prediction band of S for one more draw from the null, from its K seeds."""
    S = [d["all"]["S"][0] for k, d in summ.items()
         if re.fullmatch(re.escape(name) + r"(_x[\d.]+)?_s\d+", k) and "S" in d["all"]]
    if len(S) < 2:
        return None
    mean, sd, K = float(np.mean(S)), float(np.std(S, ddof=1)), len(S)
    half = T975[min(K - 1, 30) - 1] * sd * (1 + 1 / K) ** 0.5
    return {"K": K, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "seeds": S}


def apply_a3(summ: Dict[str, Dict], out: Dict, primary: str, go: bool) -> Tuple[bool, bool]:
    """Amendment A3 (conditions added to GO) and A4 (the PIVOT rule, L1)."""
    null = NULL_FOR.get(primary)
    band = null_band(summ, null) if null else None
    out["null"], out["null_band"] = null, band
    if band is None or null not in summ:
        out["a3"] = "no null band: neither GO nor PIVOT can be read"
        return False, False
    A = summ[primary]["all"]
    S = A.get("S", (np.nan,))[0]
    kl_p, kl_n = A.get("parent_kl"), summ[null]["all"].get("parent_kl")
    ratio = kl_p / kl_n if kl_p is not None and kl_n and kl_n > 0 else np.nan
    out["damage_ratio_parent_kl"] = ratio
    out["matched"] = bool(0.8 <= ratio <= 1.25)                                   # T2
    if not out["matched"] and ratio > 0:
        out["suggested_null_scale_factor"] = float(ratio ** 0.5)
    out["saturated"] = bool(band["mean"] < 0.5)                                   # T5
    out["S_over_null"] = S / band["mean"] if band["mean"] > 0 else np.nan
    inj = summ.get(primary + "_inj", {}).get("all", {}).get("S")
    out["S_injected"] = inj
    detects = inj is not None and inj[0] < band["low"]                            # T3
    out["positive_control_below_band"] = bool(detects)
    readable = out["matched"] and not out["saturated"]
    go = go and readable and S < band["low"] and out["S_over_null"] <= 0.8         # T1, T4
    inside = band["low"] <= S <= band["high"]                                     # A4 (L1)
    out["inside_null_band"] = bool(inside)
    pivot = readable and detects and inside
    return bool(go), bool(pivot)


def kill_go_readout(summ: Dict[str, Dict], primary: str = "gptq_w3", control: str = "noise_w3", B: int = 10000,
                    dither: str = "dither_w3") -> Dict:
    """Apply the pre-registered E1 rules (EXPERIMENTS.md 1.5, with amendment A1) to one primary variant.

    `control` and `dither` are the control runs pooled over their seeds (see pool_seeds). GO needs both."""
    A, C = summ[primary]["all"], summ[control]["all"]
    S = A.get("S", (np.nan, np.nan, np.nan))
    d_rho = paired_vs_control(A, C, "rho", B)
    d_S = paired_vs_control(A, C, "S", B)
    out = {"primary": primary, "control": control, "S": S, "S_control": C.get("S"), "d_S_vs_control": d_S,
           "rho": A["rho"], "rho_control": C["rho"], "d_rho_vs_control": d_rho,
           "dNLL": A["dNLL"][0], "dNLL_control": C["dNLL"][0]}
    ratio = A["dNLL"][0] / C["dNLL"][0] if C["dNLL"][0] > 0 else np.nan
    out["damage_matched"] = bool(2 / 3 <= ratio <= 1.5)    # amendment A1: reported, not a rule
    dis, cdis = summ[primary].get("disagree", {}), summ[control].get("disagree", {})
    if "toP_share_of_flips" in dis and "toP_share_of_flips" in cdis:
        out["d_toP_share_vs_control"] = paired_vs_control(dis, cdis, "toP_share_of_flips", B)
    go = (S[0] <= 0.8 and S[2] < 1.0) and (d_rho[0] >= 0.05 and d_rho[1] > 0) and d_S[2] < 0
    # a flip condition that cannot be computed is not passed
    go = go and "d_toP_share_vs_control" in out and out["d_toP_share_vs_control"][0] >= 0.10
    if dither in summ:      # amendment A1: S must also sit below the unbiased dither null
        D = summ[dither]["all"]
        out["S_dither"], out["d_S_vs_dither"] = D.get("S"), paired_vs_control(A, D, "S", B)
        out["d_rho_vs_dither"] = paired_vs_control(A, D, "rho", B)
        go = go and out["d_S_vs_dither"][2] < 0
    else:
        go = False
    go, pivot = apply_a3(summ, out, primary, bool(go))
    out["decision"] = "GO (H-erase)" if go else ("PIVOT (H-noise)" if pivot else "AMBIGUOUS: raise N / add a pair")
    return out


def full_readout(summ: Dict[str, Dict], B: int, delta_cos: Optional[float] = None) -> Dict:
    """Sanity gate, both pre-registered primaries (GPTQ-W3 and RTN-W3) and the joint rule of A3 (T5)."""
    out = {"sanity": sanity_gate(summ, delta_cos)}
    names = ("gptq_w3", "rtn_w3")
    for primary in names:
        if primary not in summ or "noise_w3" not in summ:
            continue
        out[primary] = kill_go_readout(summ, primary, "noise_w3", B)
        if not out["sanity"]["ok"]:
            out[primary]["decision"] = "STOP: sanity gate failed, debug before reading anything"
    res = [out[p] for p in names if p in out]
    if not out["sanity"]["ok"]:
        out["decision"] = "STOP"
    elif len(res) == 2:
        # GO: one primary meets every condition and the other's S is not above its null mean
        go = any(a["decision"].startswith("GO") and b.get("null_band") and b["S"][0] <= b["null_band"]["mean"]
                 for a, b in (res, res[::-1]))
        pivot = all(r["decision"].startswith("PIVOT") for r in res)
        out["decision"] = "GO (H-erase), replicate on a second pair" if go else (
            "PIVOT (H-noise)" if pivot else "AMBIGUOUS")
    else:
        out["decision"] = "AMBIGUOUS: both primaries are needed"
    return out


def strip_sums(summ: Dict) -> Dict:
    """Drop the per-trace sums before writing JSON."""
    return {v: {b: {k: x for k, x in r.items() if k != "_sums"} for b, r in d.items()} for v, d in summ.items()}


# ----------------------------------------------------------------------------------------------
# 7. Plots
# ----------------------------------------------------------------------------------------------
def plot_weight_summary(summary: List[Dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qs = [r["quantizer"] for r in summary]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(qs))
    ax[0].bar(x - 0.25, [r["pi"] for r in summary], 0.25, label="RL delta")
    ax[0].bar(x, [r["perm_pi"] for r in summary], 0.25, label="permuted delta")
    ax[0].bar(x + 0.25, [r["noise_pi"] for r in summary], 0.25, label="noise-matched")
    ax[0].axhline(1, color="k", lw=0.8)
    ax[0].set_xticks(x, qs); ax[0].set_title("projection retention pi (1 = unbiased)"); ax[0].legend()
    ax[1].bar(x - 0.2, [r["cos"] for r in summary], 0.4, label="RL delta")
    ax[1].bar(x + 0.2, [r["perm_cos"] for r in summary], 0.4, label="permuted delta")
    ax[1].set_xticks(x, qs); ax[1].set_title("cosine retention (signal-to-noise)"); ax[1].legend()
    bins = [f"{lo:g}-{hi:g}" for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:])]
    for r in summary:
        ax[2].plot(bins, [r[f"transmit_{lo:g}_{hi:g}"] for lo, hi in zip(RATIO_BINS[:-1], RATIO_BINS[1:])], marker="o", label=r["quantizer"])
    ax[2].axhline(1, color="k", lw=0.8); ax[2].set_title("dither check: transmitted / true delta by |d|/s")
    ax[2].tick_params(axis="x", rotation=45); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_function_summary(summ: Dict[str, Dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vs = list(summ.keys())
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for j, key in enumerate(["S", "rho"]):
        est = [summ[v]["all"].get(key, (np.nan,) * 3) for v in vs]
        ax[j].errorbar(range(len(vs)), [e[0] for e in est],
                       yerr=[[e[0] - e[1] for e in est], [e[2] - e[0] for e in est]], fmt="o")
        ax[j].set_xticks(range(len(vs)), vs, rotation=45, ha="right")
        ax[j].axhline(1 if key == "S" else 0, color="k", lw=0.8)
        ax[j].set_title({"S": "delta survival S (1 = kept)", "rho": "reversion rho (0 = none)"}[key])
    for v in vs:
        ys = [summ[v].get(f"ent_d{b}", {}).get("rho", (np.nan,))[0] for b in range(10)]
        ax[2].plot(range(10), ys, marker="o", label=v)
    ax[2].set_xlabel("FP RL entropy decile"); ax[2].set_title("rho by entropy decile"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------------------------
# 8. End-to-end driver (used by the notebook and the CLI)
# ----------------------------------------------------------------------------------------------
def variant_base(name: str) -> str:
    """'rtn_w3_inj' -> 'rtn_w3': the variant whose parent record an injected control shares."""
    return name[: -len("_inj")] if name.endswith("_inj") else name


def variant_plan(cfg: E1Config) -> List[Tuple[str, str, int, int]]:
    """List of (variant name, kind, bits, seed).

    kind in rtn | noise | dither | gptq | gptqd | rtn_inj | gptq_inj | fp2 | mxfp4 | nvfp4."""
    plan = []
    for v in cfg.tf_variants:
        if v in ("mxfp4", "nvfp4", "fp2"):
            plan.append((v, v, 4, 0))
            continue
        m = re.fullmatch(r"(rtn|noise|dither|gptqd|gptqt|gptq)_w(\d+)(_inj)?", v)
        assert m, f"unknown variant {v}"
        kind, bits = m.group(1) + (m.group(3) or ""), int(m.group(2))
        if kind in ("noise", "dither", "gptqd"):
            seeds = {"noise": cfg.noise_seeds, "dither": cfg.dither_seeds, "gptqd": cfg.gptqd_seeds}[kind]
            scale = cfg.null_scale.get({"dither": f"rtn_w{bits}", "gptqd": f"gptq_w{bits}"}.get(kind, ""), 1.0)
            tag = "" if scale == 1.0 else f"_x{scale:g}"     # a rescaled null gets its own records
            plan += [(f"{v}{tag}_s{s}", kind, bits, s) for s in seeds]
        elif kind == "gptq":
            plan += [(v if s == 0 else f"{v}_s{s}", "gptq", bits, s) for s in cfg.gptq_seeds]
        else:
            plan.append((v, kind, bits, 0))
    return plan


def self_trace_calibration(model, tok, cfg: E1Config) -> List[torch.Tensor]:
    """calib_n windows of calib_len tokens from the RL model's own traces on held-out MATH-500 problems.

    The traces are made once, by the unquantized child (which runs first), and reused for the parent."""
    path = os.path.join(cfg.out_dir, "calib_traces.jsonl")
    if not os.path.exists(path):
        assert model.config._name_or_path == cfg.child_id, "calibration traces must come from the child"
        held = load_math500(cfg.n_traces + cfg.calib_traces_n, cfg.trace_seed)[cfg.n_traces:]   # not evaluated
        assert held, "no held-out problems left for calibration"
        save_jsonl(generate_traces(model, tok, held, cfg), path)
    stream = torch.tensor([i for t in load_jsonl(path) for i in t["prompt_ids"] + t["gen_ids"]])
    assert len(stream) > cfg.calib_len + 1, "not enough calibration tokens"
    rng = random.Random(0)
    return [stream[s:s + cfg.calib_len].clone() for s in
            (rng.randrange(0, len(stream) - cfg.calib_len) for _ in range(cfg.calib_n))]


_STARTED = time.time()                                   # the library is imported at the start of a session


def out_of_time(cfg: E1Config) -> bool:
    return cfg.time_budget_h > 0 and time.time() - _STARTED > cfg.time_budget_h * 3600


def pending_records(cfg: E1Config) -> List[str]:
    """Records the plan still lacks (empty when the function level is complete)."""
    want = ["RL.pt", "P.pt"]
    for name, *_ in variant_plan(cfg):
        want += [f"RL@{name}.pt"] + ([] if name.endswith("_inj") else [f"P@{name}.pt"])
    return [f for f in want if not os.path.exists(os.path.join(cfg.out_dir, "tf", f))]


def run_function_level(cfg: E1Config, traces: List[Dict], which: str, ref_ids=None,
                       parent_weights: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[Optional[list], List[Dict]]:
    """Load one model ('child' or 'parent'), record FP and every quantized variant.

    The child must run first: its FP pass defines the shared top-K ids (returned)."""
    device = get_device()
    repo, rev = (cfg.child_id, cfg.child_revision) if which == "child" else (cfg.parent_id, cfg.parent_revision)
    tag = "RL" if which == "child" else "P"
    rdir = os.path.join(cfg.out_dir, "tf")
    fp_path = os.path.join(rdir, f"{tag}.pt")
    rows_path = os.path.join(cfg.out_dir, f"gptq_rows_{tag}.jsonl")
    gptq_rows = load_jsonl(rows_path) if os.path.exists(rows_path) else []
    plan = variant_plan(cfg)
    if which == "parent":
        plan = [p for p in plan if not p[0].endswith("_inj")]     # injected controls change the child only
    todo = [p for p in plan if not os.path.exists(os.path.join(rdir, f"{tag}@{p[0]}.pt"))]
    if os.path.exists(fp_path):
        if ref_ids is None:
            ref_ids = load_record(fp_path)["ids"]
        if not todo:
            print(f"[{tag}] all records present, skipping")
            return ref_ids, gptq_rows
    model, tok = load_model(repo, rev, cfg.dtype, device)
    cfg.dtype = str(model.dtype).replace("torch.", "")     # parent must use the child's dtype
    if not os.path.exists(fp_path):
        t0 = time.time()
        rec = teacher_forced_record(model, traces, cfg.topk, cfg.lm_head_chunk, ref_ids)
        if ref_ids is None:
            ref_ids = rec["ids"]
        save_record(rec, fp_path)
        print(f"[{tag}] FP recorded ({time.time() - t0:.0f}s)")
        del rec
    saved = snapshot_weights(model)
    calib_cache = {}
    injected = None
    for name, kind, bits, seed in todo:
        if out_of_time(cfg):
            print(f"[{tag}] time budget of {cfg.time_budget_h} h reached; stopping before {name}. "
                  "Rerun with this output attached to resume.")
            break
        t0 = time.time()
        source = saved
        if kind.endswith("_inj"):
            assert parent_weights is not None, "injected controls need the parent weights"
            if injected is None:      # W_P + keep * (W_RL - W_P)
                injected = dict(saved)
                for n in block_linears(model):
                    Wp = parent_weights[n].to(saved[n].device, torch.float32)
                    Wr = saved[n].to(torch.float32)
                    injected[n] = (Wp + cfg.inject_keep * (Wr - Wp)).to(saved[n].dtype)
            source = injected
            restore_weights(model, injected)
        scale = cfg.null_scale.get({"dither": f"rtn_w{bits}", "gptqd": f"gptq_w{bits}"}.get(kind, ""), 1.0)
        base_kind = kind.replace("_inj", "")
        if base_kind in ("rtn", "noise", "dither"):
            apply_rtn(model, source, base_kind, bits, cfg.group_size, seed, scale)
        elif kind in ("mxfp4", "nvfp4"):
            apply_fp4(model, saved, kind)
        elif base_kind == "gptqt":                     # A6, report only: GPTQ calibrated on the RL model's traces
            if "self" not in calib_cache:
                calib_cache["self"] = self_trace_calibration(model, tok, cfg)
            rows = gptq_quantize_model(model, calib_cache["self"], bits, cfg.group_size, cfg.gptq_damp)
            for r in rows:
                r.update(variant=name, model=tag)
            gptq_rows = [r for r in gptq_rows if r["variant"] != name] + rows
            save_jsonl(gptq_rows, rows_path)
        elif base_kind in ("gptq", "gptqd"):
            cseed = seed if base_kind == "gptq" else 0     # the null varies the dither, not the calibration
            if cseed not in calib_cache:
                held = load_jsonl(cfg.calib_traces_path) if cfg.calib_source == "traces" else None
                calib_cache[cseed] = calibration_ids(tok, cfg, seed=cseed, traces=held)
            rows = gptq_quantize_model(model, calib_cache[cseed], bits, cfg.group_size, cfg.gptq_damp,
                                       parent_weights=parent_weights if kind == "gptq" and tag == "RL" else None,
                                       dither_seed=seed if base_kind == "gptqd" else None, amp=scale)
            for r in rows:
                r.update(variant=name, model=tag)
            gptq_rows = [r for r in gptq_rows if r["variant"] != name] + rows
            save_jsonl(gptq_rows, rows_path)
        rec = teacher_forced_record(model, traces, cfg.topk, cfg.lm_head_chunk, ref_ids)
        save_record(rec, os.path.join(rdir, f"{tag}@{name}.pt"))
        del rec
        restore_weights(model, saved)
        print(f"[{tag}] {name} recorded ({time.time() - t0:.0f}s)")
    del model, saved, injected
    free_memory()
    return ref_ids, gptq_rows


def parent_linear_weights(cfg: E1Config) -> Dict[str, torch.Tensor]:
    """Parent block-linear weights as CPU tensors in cfg.dtype, keyed like block_linears() names."""
    pp = snapshot(cfg.parent_id, cfg.parent_revision)
    ip = tensor_index(pp)
    out = {}
    for k, f in ip.items():
        if LINEAR_RE.match(k):
            out[k[: -len(".weight")]] = load_tensor(f, k).to(getattr(torch, cfg.dtype))
    return out


def compute_all_metrics(cfg: E1Config) -> Dict[str, Dict]:
    rdir = os.path.join(cfg.out_dir, "tf")
    R = load_record(os.path.join(rdir, "RL.pt"))
    Pm = load_record(os.path.join(rdir, "P.pt"))
    ent_edges = entropy_deciles(R)
    kl_all = []
    for i in range(len(R["lpk"])):
        lR, lP = _logp(R, i), _logp(Pm, i)
        pi = lR.exp(); pi = pi / pi.sum(-1, keepdim=True)
        kl_all.append((pi * (lR - lP)).sum(-1))
    kl_edges = np.quantile(torch.cat(kl_all).numpy(), np.linspace(0, 1, 11))
    summ = {}
    for name, kind, bits, seed in variant_plan(cfg):
        Q = load_record(os.path.join(rdir, f"RL@{name}.pt"))
        qp_path = os.path.join(rdir, f"P@{variant_base(name)}.pt")   # same quantizer (and noise seed) on the parent
        QP = load_record(qp_path) if os.path.exists(qp_path) else None
        summ[name] = variant_summary(R, Pm, Q, QP, cfg.bootstrap, ent_edges, kl_edges)
        if QP is not None and not name.endswith("_inj"):
            summ[name]["all"]["parent_kl"] = parent_kl(Pm, QP)
        print(f"  metrics {name}: S={summ[name]['all'].get('S', (np.nan,))[0]:.3f} rho={summ[name]['all']['rho'][0]:.3f}")
        del Q, QP
    for v in cfg.tf_variants:
        pooled = pool_seeds(summ, v, cfg.bootstrap)
        if pooled:
            kls = [d["all"]["parent_kl"] for k, d in summ.items()
                   if re.fullmatch(re.escape(v) + r"(_x[\d.]+)?(_s\d+)?", k) and "parent_kl" in d.get("all", {})]
            if kls:
                pooled["all"]["parent_kl"] = float(np.mean(kls))
            summ[v] = pooled
    return summ


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="E1 reversion diagnostic")
    ap.add_argument("--config", help="JSON file with E1Config fields")
    ap.add_argument("--steps", default="weights,traces,tf,metrics")
    args = ap.parse_args(argv)
    cfg = E1Config(**(json.load(open(args.config)) if args.config else {}))
    cfg.tf_variants, cfg.weight_quantizers = tuple(cfg.tf_variants), tuple(cfg.weight_quantizers)
    os.makedirs(cfg.out_dir, exist_ok=True)
    pin_revisions(cfg)
    check_resume(cfg)
    cfg.save(os.path.join(cfg.out_dir, "config.json"))
    steps = set(args.steps.split(","))
    if "weights" in steps and not os.path.exists(os.path.join(cfg.out_dir, "weights_summary.json")):
        rows = weight_level_analysis(cfg)
        save_jsonl(rows, os.path.join(cfg.out_dir, "weights_rows.jsonl"))
        summ = summarize_weight_rows(rows)
        json.dump(summ, open(os.path.join(cfg.out_dir, "weights_summary.json"), "w"), indent=2)
        plot_weight_summary(summ, os.path.join(cfg.out_dir, "weights_summary.png"))
    tpath = os.path.join(cfg.out_dir, "traces.jsonl")
    if "traces" in steps and not os.path.exists(tpath):
        model, tok = load_model(cfg.child_id, cfg.child_revision, cfg.dtype, get_device())
        traces = generate_traces(model, tok, load_math500(cfg.n_traces, cfg.trace_seed), cfg)
        save_jsonl(traces, tpath)
        del model
        free_memory()
    if "tf" in steps:
        traces = load_jsonl(tpath)
        pw = parent_linear_weights(cfg)
        ref_ids, rows_c = run_function_level(cfg, traces, "child", parent_weights=pw)
        del pw
        _, rows_p = run_function_level(cfg, traces, "parent", ref_ids=ref_ids)
        save_jsonl(rows_c + rows_p, os.path.join(cfg.out_dir, "gptq_rows.jsonl"))
    if "metrics" in steps:
        if pending_records(cfg):
            print(f"{len(pending_records(cfg))} records still missing; run again to resume. No verdict.")
            return
        summ = compute_all_metrics(cfg)
        readout = full_readout(summ, cfg.bootstrap, run_delta_cosine(cfg))
        json.dump({"summary": strip_sums(summ), "readout": readout},
                  open(os.path.join(cfg.out_dir, "function_summary.json"), "w"), indent=2, default=float)
        plot_function_summary(summ, os.path.join(cfg.out_dir, "function_summary.png"))
        print(json.dumps(readout, indent=2, default=float))


if __name__ == "__main__":
    main()
