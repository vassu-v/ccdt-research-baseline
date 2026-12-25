"""E2: does the E1 signal show up in accuracy and length on MATH-500 / AIME? (topic/EXPERIMENTS.md 2)

Generation runs with HF `generate` in fp16 (a free Kaggle T4). Quantizers and GPTQ are imported from
e1_reversion.py; weights are fake-quantized in place and never written to disk.

    python3 scripts/e2_generate.py --config cfg.json --steps generate,metrics
    python3 scripts/e2_generate.py --steps metrics --out results/e2/P1      # CPU, from saved outputs

Layout of out_dir:  <variant>/meta.json  and  <variant>/<dataset>_bNNNNN.jsonl.gz  (one file per batch,
written atomically, so a stopped session loses at most the batch in flight). Rerunning with the same
config skips finished batches. Every variant uses the same prompts (the RL child's template), the same
batch composition, the same per-batch seed and the same sampling settings.

"CoT length" is the number of generated tokens (reasoning and final answer), stop token included.
Grading needs math-verify (pip install "math-verify[antlr4_13_2]==0.9.0"); generation does not.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_reversion as E

# ----------------------------------------------------------------------------------------------
# Presets (topic/MODELS.md; commit hashes read from the Hub on 2026-12-23)
# ----------------------------------------------------------------------------------------------
_R1D = ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562")
_DSR = ("agentica-org/DeepScaleR-1.5B-Preview", "e3f524ce413a296b4d388e7560dd5c82c1c56725")
_QM = ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2")
PAIRS = {  # name: (parent, child)
    "P1": (_R1D, _DSR),
    "P2": (_DSR, ("l3lab/L1-Qwen-1.5B-Exact", "b1fa57f192f0b14bd033d0085faaa80cdc39694b")),
    "P4": (_QM, ("sail/Qwen2.5-Math-1.5B-Oat-Zero", "a98e477854071157a450e57dd45fd0684b6fa38a")),
    "C1": (_QM, _R1D),       # SFT control; the parent's own template differs (reported at run time)
}

DATASETS = {  # name: (repo, revision, split)
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test"),
    "aime24": ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103", "test"),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test"),
}
GROUPS = {"math500": ("math500",), "aime": ("aime24", "aime25")}

# Priority order: the four variants needed for the primary comparison come first.
CORE_VARIANTS = ("rl", "p", "rl_gptq_w3", "rl_noise_w3", "rl_rtn_w3", "rl_gptq_w4", "p_gptq_w3", "p_noise_w3")
OPTIONAL_VARIANTS = ("rl_nvfp4", "rl_mxfp4", "rl_gptq_w2")

MARKER_RE = re.compile(r"\b(wait|alternatively|hmm+)\b", re.IGNORECASE)
VARIANT_RE = re.compile(r"^(rl|p)(?:_(?:(rtn|noise|dither|gptq)_w(\d)|(mxfp4|nvfp4)))?$")


@dataclass
class E2Config:
    pair: str = "P1"
    parent_id: Optional[str] = None          # None = take from PAIRS[pair]
    child_id: Optional[str] = None
    parent_revision: Optional[str] = None
    child_revision: Optional[str] = None

    variants: Tuple[str, ...] = CORE_VARIANTS
    datasets: Tuple[str, ...] = ("math500", "aime24", "aime25")
    k_math: int = 4
    k_aime: int = 16
    n_math: Optional[int] = None             # None = all problems
    n_aime: Optional[int] = None             # per year

    temperature: float = 0.6
    top_p: float = 0.95
    max_new_tokens: int = 8192
    batch_size: int = 8                          # 32 does not fit a T4 in float32 at 8k tokens (computed)
    seed: int = 0
    prompt_suffix: str = " Let's think step by step and output the final answer within \\boxed{}."

    group_size: int = 128
    noise_seed: int = 0
    match_n: int = 16                            # parent traces used to match noise damage to GPTQ (E2-A1)
    gptq_seed: int = 0
    gptq_damp: float = 0.01
    calib_n: int = 64
    calib_len: int = 1024

    dtype: str = "float32"                       # as E1 (A5): fp16 distorts the RL delta
    out_dir: str = "results/e2/P1"
    time_budget_h: float = 11.0              # no new batch is started that would pass this
    bootstrap: int = 10000
    smoke: bool = False

    def __post_init__(self):
        self.variants, self.datasets = tuple(self.variants), tuple(self.datasets)
        if self.parent_id is None or self.child_id is None:
            (p, prev), (c, crev) = PAIRS[self.pair]
            if self.parent_id is None:
                self.parent_id, self.parent_revision = p, self.parent_revision or prev
            if self.child_id is None:
                self.child_id, self.child_revision = c, self.child_revision or crev
        for v in self.variants:
            parse_variant(v)
        for d in self.datasets:
            if d not in DATASETS:
                raise ValueError(f"unknown dataset {d!r}; choose from {sorted(DATASETS)}")


# Fields that change what is generated. They must match between sessions and between variants.
RUN_FIELDS = ("pair", "parent_id", "child_id", "parent_revision", "child_revision", "k_math", "k_aime", "n_math",
              "n_aime", "temperature", "top_p", "max_new_tokens", "batch_size", "seed", "prompt_suffix",
              "group_size", "noise_seed", "gptq_seed", "gptq_damp", "calib_n", "calib_len", "dtype", "smoke")


def parse_variant(name: str) -> Tuple[str, str, int]:
    """'rl_gptq_w3' -> ('rl', 'gptq', 3); 'p' -> ('p', 'fp', 0); 'rl_nvfp4' -> ('rl', 'nvfp4', 4)."""
    m = VARIANT_RE.match(name)
    if not m:
        raise ValueError(f"bad variant name {name!r}")
    side, kind, bits, fp4 = m.groups()
    if fp4:
        return side, fp4, 4
    return side, kind or "fp", int(bits or 0)


# ----------------------------------------------------------------------------------------------
# Problems, prompts, jobs
# ----------------------------------------------------------------------------------------------
def load_problems(name: str, n: Optional[int], seed: int) -> List[Dict]:
    """Fixed order: by (MATH level, id), so that batches hold problems of similar length."""
    from datasets import load_dataset
    repo, rev, split = DATASETS[name]
    ds = load_dataset(repo, split=split, revision=rev)
    rows = []
    for i in range(len(ds)):
        r = ds[i]
        ans = r.get("answer")
        if ans is None:
            ans = r.get("solution")          # math-ai/aime24 has no `answer` column
        ans = str(ans).strip()
        if name.startswith("aime"):
            ans = (E.extract_boxed(ans) or ans).strip().strip("$").strip()
            if not (ans.isdigit() and 0 <= int(ans) <= 999):
                raise ValueError(f"{name} row {i}: expected an integer answer 0..999, got {ans[:80]!r}")
        level = r.get("level")
        pid = r.get("unique_id") or r.get("id")
        rows.append(dict(problem_id=str(i if pid is None else pid), problem=r["problem"], answer=ans,
                         level=int(level) if level is not None else 0, row=i))
    if n is not None and n < len(rows):
        rows = random.Random(seed).sample(rows, n)
    return sorted(rows, key=lambda x: (x["level"], x["row"]))


def build_batches(problems: List[Dict], k: int, batch_size: int) -> List[List[Tuple[Dict, int]]]:
    """One sample round after another: raising k later only appends batches."""
    return [[(p, s) for p in problems[i:i + batch_size]] for s in range(k)
            for i in range(0, len(problems), batch_size)]


def batch_seed(seed: int, dataset: str, index: int) -> int:
    return int(hashlib.sha256(f"{seed}|{dataset}|{index}".encode()).hexdigest()[:8], 16)


def batch_path(out_dir: str, variant: str, dataset: str, index: int) -> str:
    return os.path.join(out_dir, variant, f"{dataset}_b{index:05d}.jsonl.gz")


def atomic_write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path + ".tmp", "wt", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def read_batch(path: str) -> List[Dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stop_token_ids(cfg: E2Config, tok) -> List[int]:
    """One stop set for all variants: tokenizer EOS plus both repos' generation_config EOS ids."""
    ids = set() if tok.eos_token_id is None else {int(tok.eos_token_id)}
    for repo, rev in ((cfg.parent_id, cfg.parent_revision), (cfg.child_id, cfg.child_revision)):
        path = os.path.join(E.snapshot(repo, rev), "generation_config.json")
        if os.path.exists(path):
            with open(path) as f:
                e = json.load(f).get("eos_token_id")
            if e is not None:
                ids.update(e if isinstance(e, list) else [e])
    if not ids:
        raise RuntimeError("no end-of-sequence token found")
    return sorted(ids)


# ----------------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def generate_batch(model, prompts: List[List[int]], cfg: E2Config, stop_ids: List[int], pad_id: int,
                   seed: int) -> List[Tuple[List[int], bool]]:
    """Left-padded sampling. Returns (generated ids up to and including the stop token, hit_cap)."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class Finite(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if torch.isnan(scores).any() or not torch.isfinite(scores.max(-1).values).all():
                raise RuntimeError("non-finite logits during generation (fp16 overflow?): rerun all variants "
                                   "with dtype float32 in a new out_dir")
            return scores

    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    for r, p in enumerate(prompts):
        ids[r, width - len(p):] = torch.tensor(p)
        att[r, width - len(p):] = 1
    E.set_seed(seed)
    out = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), do_sample=True,
                         temperature=cfg.temperature, top_p=cfg.top_p, top_k=0, repetition_penalty=1.0,
                         max_new_tokens=cfg.max_new_tokens, eos_token_id=stop_ids, pad_token_id=pad_id,
                         use_cache=True, logits_processor=LogitsProcessorList([Finite()]))
    stop, res = set(stop_ids), []
    for row in out[:, width:].tolist():
        end = next((i for i, t in enumerate(row) if t in stop), None)
        res.append((row, True) if end is None else (row[:end + 1], False))
    return res


def weights_checksum(model) -> str:
    h = hashlib.sha256()
    for name, mod in sorted(E.block_linears(model).items()):
        h.update(name.encode())
        h.update(mod.weight.detach().flatten()[::97].float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def apply_scaled_noise(model, saved: Dict, bits: int, group: int, seed: int, amp: float) -> None:
    """W + amp * (RTN-variance uniform noise); amp = 1 is E1's noise control."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for n, m in E.block_linears(model).items():
            W = saved[n].to(m.weight.device, torch.float32)
            m.weight.copy_((W + amp * (E.noise_matched(W, bits, group, gen) - W)).to(m.weight.dtype))


def match_noise_amplitude(cfg: E2Config, tok, device, bits: int, cache: Dict) -> Dict:
    """Amendment E2-A1: scale the noise control until it damages the PARENT as much as GPTQ does.

    Damage = mean per-token KL(FP parent || quantized parent) on traces the FP parent samples for 16 GSM8K test
    problems (none of them is evaluated; the RL child and its accuracy are not looked at). The amplitude is
    computed once, saved to noise_match_w<bits>.json and reused."""
    path = os.path.join(cfg.out_dir, f"noise_match_w{bits}.json")
    made_for = dict(parent_id=cfg.parent_id, parent_revision=cfg.parent_revision, dtype=cfg.dtype, seed=cfg.seed,
                    noise_seed=cfg.noise_seed, gptq_seed=cfg.gptq_seed, gptq_damp=cfg.gptq_damp,
                    group_size=cfg.group_size, calib_n=cfg.calib_n, calib_len=cfg.calib_len, match_n=cfg.match_n)
    if os.path.exists(path):
        old = _load_json(path, {})
        if old.get("made_for") != made_for:
            raise RuntimeError(f"{path} was computed with other settings; use a new out_dir")
        return old
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test",
                      revision="740312add88f781978c0658806c59bc2815b9866")
    idx = list(range(len(ds)))
    random.Random(cfg.seed).shuffle(idx)
    problems = [dict(problem_id=int(i), problem=ds[i].get("question") or ds[i]["problem"], answer=str(ds[i]["answer"]))
                for i in idx[:cfg.match_n]]
    model, _ = E.load_model(cfg.parent_id, cfg.parent_revision, cfg.dtype, device)
    model.eval()
    tc = E.E1Config(temperature=cfg.temperature, top_p=cfg.top_p, max_new_tokens=min(cfg.max_new_tokens, 1024),
                    gen_batch_size=cfg.batch_size, prompt_suffix=cfg.prompt_suffix, trace_seed=cfg.seed)
    traces = E.generate_traces(model, tok, problems, tc)
    ref = E.teacher_forced_record(model, traces, 32, 256)
    saved = E.snapshot_weights(model)
    kl = lambda: E.parent_kl(ref, E.teacher_forced_record(model, traces, 32, 256, ref["ids"]))
    quantize_variant(model, tok, saved, f"p_gptq_w{bits}", cfg, cache)
    target = kl()
    lo, hi, tried = 0.05, 4.0, []
    amp = 1.0
    for _ in range(14):
        E.restore_weights(model, saved)
        apply_scaled_noise(model, saved, bits, cfg.group_size, cfg.noise_seed, amp)
        ratio = kl() / target
        tried.append([amp, ratio])
        if 0.95 <= ratio <= 1.05:
            break
        lo, hi = (amp, hi) if ratio < 1 else (lo, amp)
        amp = (lo * hi) ** 0.5
    else:
        raise RuntimeError(f"could not match noise damage to GPTQ-W{bits}: (amplitude, ratio) tried {tried}")
    out = dict(amplitude=amp, ratio=ratio, kl_gptq_parent=target, bits=bits, tried=tried,
               made_for=made_for, n_problems=len(problems), n_tokens=sum(t["n_gen"] for t in traces))
    atomic_write(path, json.dumps(out, indent=2))
    del model, saved
    E.free_memory()
    return out


def quantize_variant(model, tok, saved: Dict, variant: str, cfg: E2Config, cache: Dict) -> None:
    _, kind, bits = parse_variant(variant)
    if kind == "fp":
        return
    if kind == "noise":
        apply_scaled_noise(model, saved, bits, cfg.group_size, cfg.noise_seed, cache["noise_match"][bits]["amplitude"])
    elif kind in ("rtn", "dither"):
        E.apply_rtn(model, saved, kind, bits, cfg.group_size, cfg.noise_seed)
    elif kind in ("mxfp4", "nvfp4"):
        E.apply_fp4(model, saved, kind)
    else:
        if "calib" not in cache:             # one calibration set (child tokenizer) for P and RL
            c = E.E1Config(calib_n=cfg.calib_n, calib_len=cfg.calib_len)
            cache["calib"] = E.calibration_ids(tok, c, seed=cfg.gptq_seed)
        E.gptq_quantize_model(model, cache["calib"], bits, cfg.group_size, cfg.gptq_damp)


def _load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def _check_meta(meta: Dict, run: Dict, path: str) -> None:
    old = meta.get("run", {})
    diff = sorted(k for k in run if k in old and old[k] != run[k]
                  and not (k in ("k_math", "k_aime") and run[k] > old[k]))    # more samples may be added
    if diff:
        raise RuntimeError(f"{path} was written with different settings for {diff}; use a new out_dir")


def run_generate(cfg: E2Config, worker: int = 0, n_workers: int = 1, deadline: Optional[float] = None) -> Dict:
    """Generate every missing batch of this worker's variants (variants[worker::n_workers]).

    Datasets are the outer loop, so MATH-500 (the primary endpoint) is finished before AIME."""
    from transformers import AutoTokenizer, GenerationConfig
    if deadline is None:
        deadline = time.time() + cfg.time_budget_h * 3600
    device = E.get_device()
    variants = list(cfg.variants)[worker::n_workers]
    run = json.loads(json.dumps({k: getattr(cfg, k) for k in RUN_FIELDS}))
    for v in variants:
        path = os.path.join(cfg.out_dir, v, "meta.json")
        _check_meta(_load_json(path, {}), run, path)

    tok = AutoTokenizer.from_pretrained(cfg.child_id, revision=cfg.child_revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ptok = AutoTokenizer.from_pretrained(cfg.parent_id, revision=cfg.parent_revision)
    stop_ids = stop_token_ids(cfg, tok)

    data = {}
    for d in cfg.datasets:
        is_math = d == "math500"
        problems = load_problems(d, cfg.n_math if is_math else cfg.n_aime, cfg.seed)
        prompts = {p["problem_id"]: E.build_prompt_ids(tok, p["problem"], cfg.prompt_suffix) for p in problems}
        if len(prompts) != len(problems):
            raise ValueError(f"{d}: problem ids are not unique")
        sha = hashlib.sha256(json.dumps([[p["problem_id"], prompts[p["problem_id"]], p["answer"]]
                                         for p in problems]).encode()).hexdigest()[:16]
        same = prompts[problems[0]["problem_id"]] == E.build_prompt_ids(ptok, problems[0]["problem"], cfg.prompt_suffix)
        if not same:
            print(f"[warn] {d}: the parent's own template gives other token ids than the child's; the child's "
                  "is used for every variant, so parent numbers may be handicapped")
        data[d] = dict(batches=build_batches(problems, cfg.k_math if is_math else cfg.k_aime, cfg.batch_size),
                       prompts=prompts, sha=sha, parent_template_matches=bool(same))

    loaded = {"side": None, "model": None, "saved": None, "fp_sha": None}
    cache: Dict = {}
    longest, stopped = 0.0, False
    for v in variants:                           # before any noise batch: match its damage to GPTQ (E2-A1)
        side, kind, bits = parse_variant(v)
        if kind == "noise":
            cache.setdefault("noise_match", {})[bits] = match_noise_amplitude(cfg, tok, device, bits, cache)
    for d in cfg.datasets:
        info = data[d]
        for v in variants:
            todo = [i for i in range(len(info["batches"])) if not os.path.exists(batch_path(cfg.out_dir, v, d, i))]
            if not todo or stopped:
                continue
            if time.time() + max(1.15 * longest, 0.0) >= deadline:
                stopped = True
                continue
            side = parse_variant(v)[0]
            if loaded["side"] != side:
                loaded.update(side=None, model=None, saved=None)
                model = saved = None                       # drop the old side before loading the other
                E.free_memory()
                repo, rev = (cfg.child_id, cfg.child_revision) if side == "rl" else (cfg.parent_id, cfg.parent_revision)
                model, _ = E.load_model(repo, rev, cfg.dtype, device)
                got = str(model.dtype).replace("torch.", "")
                if got != cfg.dtype:
                    raise RuntimeError(f"{repo} fell back to {got}; all variants must share one dtype, so set "
                                       f"dtype={got!r} and use a new out_dir")
                model.generation_config = GenerationConfig()      # ignore per-repo sampling defaults
                loaded.update(side=side, model=model, saved=E.snapshot_weights(model),
                              fp_sha=weights_checksum(model))
            model, saved = loaded["model"], loaded["saved"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            quantize_variant(model, tok, saved, v, cfg, cache)
            q_seconds = time.time() - t0

            meta_path = os.path.join(cfg.out_dir, v, "meta.json")
            meta = _load_json(meta_path, {})
            sha = weights_checksum(model)
            old = meta.get("weights_sha", [])
            if old and sha not in old:
                print(f"[warn] {v}: quantized weights differ from the earlier session's ({old} -> {sha})")
            prompt_sha = meta.get("prompt_sha", {})
            if prompt_sha.get(d, info["sha"]) != info["sha"]:
                raise RuntimeError(f"{v}/{d}: prompts differ from the saved batches; use a new out_dir")
            prompt_sha[d] = info["sha"]
            session = dict(dataset=d, start=time.time(), quantize_seconds=round(q_seconds, 1),
                           gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                           torch=torch.__version__, transformers=__import__("transformers").__version__)
            meta.update(variant=v, run=run, prompt_sha=prompt_sha, stop_ids=stop_ids,
                        weights_sha=sorted(set(old) | {sha}), sessions=meta.get("sessions", []) + [session],
                        parent_template_matches=info["parent_template_matches"])
            meta.setdefault("n_batches", {})[d] = len(info["batches"])
            if parse_variant(v)[1] == "noise":
                meta["noise_match"] = cache["noise_match"][parse_variant(v)[2]]
            atomic_write(meta_path, json.dumps(meta, indent=2))

            tok_sum, sec_sum, n_sum = 0, 0.0, 0
            for j, i in enumerate(todo):
                if time.time() + 1.15 * longest >= deadline:
                    stopped = True
                    break
                batch = info["batches"][i]
                t0 = time.time()
                outs = generate_batch(model, [info["prompts"][p["problem_id"]] for p, _ in batch], cfg,
                                      stop_ids, tok.pad_token_id, batch_seed(cfg.seed, d, i))
                sec = time.time() - t0
                longest = max(longest, sec)
                recs = [dict(problem_id=p["problem_id"], sample=s, answer=p["answer"], level=p["level"],
                             n_gen=len(g), capped=bool(c), text=tok.decode(g, skip_special_tokens=True))
                        for (p, s), (g, c) in zip(batch, outs)]
                atomic_write(batch_path(cfg.out_dir, v, d, i), "".join(json.dumps(r) + "\n" for r in recs))
                tok_sum, sec_sum, n_sum = tok_sum + sum(r["n_gen"] for r in recs), sec_sum + sec, n_sum + len(recs)
                left = sum(len(info["batches"][x]) for x in todo[j + 1:])
                print(f"[w{worker}] {v} {d} batch {i + 1}/{len(info['batches'])}: {sec:.0f}s, "
                      f"{tok_sum / sec_sum:.0f} tok/s, mean len {tok_sum / n_sum:.0f}, "
                      f"about {left * sec_sum / n_sum / 3600:.2f} h left for this variant and dataset", flush=True)
            session.update(seconds=round(sec_sum, 1), tokens=tok_sum, samples=n_sum,
                           peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None)
            atomic_write(meta_path, json.dumps(meta, indent=2))
            E.restore_weights(model, saved)
            if weights_checksum(model) != loaded["fp_sha"]:
                raise RuntimeError("weights were not restored")
    missing = [(v, d, i) for d in cfg.datasets for v in variants for i in range(len(data[d]["batches"]))
               if not os.path.exists(batch_path(cfg.out_dir, v, d, i))]
    if missing:
        print(f"[w{worker}] stopped with {len(missing)} batches left (time budget); rerun to resume")
    return {"complete": not missing, "missing": len(missing)}


# ----------------------------------------------------------------------------------------------
# Grading
# ----------------------------------------------------------------------------------------------
SPACING_RE = re.compile(r"(?<!\\)\\[,!;:]")      # \, \! \; \: (math-verify misparses "\, 58,500")


def answers_equal(gold: str, pred: str) -> bool:
    """LaTeX/sympy equivalence through math-verify, after an exact-string shortcut."""
    gold, pred = (SPACING_RE.sub("", x).strip() for x in (gold, pred))
    if E._norm_ans(gold) == E._norm_ans(pred) and E._norm_ans(gold):
        return True
    try:
        from math_verify import LatexExtractionConfig, parse, verify
    except ImportError as e:
        raise ImportError('grading needs: pip install "math-verify[antlr4_13_2]==0.9.0"') from e
    kw = dict(extraction_config=[LatexExtractionConfig()], parsing_timeout=5)
    g, p = parse(f"${gold}$", **kw), parse(f"${pred}$", **kw)
    if not g or not p:
        return False
    return bool(verify(g, p, timeout_seconds=5))       # order matters: gold first


def grade(text: str, gold: str) -> Tuple[bool, bool]:
    """(correct, has a \\boxed answer). The last box counts; no box counts as wrong."""
    ans = E.extract_boxed(text)
    if ans is None or not ans.strip():
        return False, False
    return answers_equal(gold, ans), True


def has_loop(text: str, repeats: int = 4, min_span: int = 200, max_period: int = 400) -> bool:
    """True if the output ends in one string repeated `repeats` or more times."""
    for p in range(1, max_period + 1):
        span = max(repeats * p, min_span)
        if span > len(text):
            continue
        tail = text[-span:]
        if tail[p:] == tail[:-p]:
            return True
    return False


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def load_variant(out_dir: str, variant: str, datasets: Sequence[str], cache: Dict) -> Dict[tuple, Dict]:
    """(dataset, problem_id, sample) -> graded numbers."""
    res = {}
    vdir = os.path.join(out_dir, variant)
    for fn in sorted(os.listdir(vdir)):
        m = re.match(r"(.+)_b\d+\.jsonl\.gz$", fn)
        if not m or m.group(1) not in datasets:
            continue
        for r in read_batch(os.path.join(vdir, fn)):
            key = (r["answer"], r["text"])
            if key not in cache:
                cache[key] = grade(r["text"], r["answer"])
            correct, boxed = cache[key]
            res[(m.group(1), r["problem_id"], r["sample"])] = dict(
                acc=float(correct), length=float(r["n_gen"]), cap=float(r["capped"]),
                loop=float(has_loop(r["text"])), no_box=float(not boxed),
                markers=float(len(MARKER_RE.findall(r["text"]))))
    return res


METRICS = ("acc", "length", "cap", "loop", "no_box", "markers_per_1k")


def _per_problem(recs: Dict, keys: List[tuple], problems: List[tuple]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """metric -> (numerator, denominator) per problem."""
    pos = {p: i for i, p in enumerate(problems)}
    sums = {m: np.zeros(len(problems)) for m in ("acc", "length", "cap", "loop", "no_box", "markers", "n")}
    for k in keys:
        i = pos[k[:2]]
        for m in sums:
            sums[m][i] += 1.0 if m == "n" else recs[k][m]
    out = {m: (sums[m], sums["n"]) for m in ("acc", "length", "cap", "loop", "no_box")}
    out["markers_per_1k"] = (1000.0 * sums["markers"], sums["length"])
    return out


def _point(nd) -> float:
    return float(nd[0].sum() / max(nd[1].sum(), 1e-30))


def _boots(nd, idx: np.ndarray) -> np.ndarray:
    return nd[0][idx].sum(1) / np.maximum(nd[1][idx].sum(1), 1e-30)


def _ci(est: float, boots: np.ndarray) -> List[float]:
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(est), float(lo), float(hi)]


def reversion_index(q, rl, p, idx) -> Tuple[Dict, Optional[np.ndarray]]:
    """B = (m_Q - m_RL) / (m_P - m_RL). Defined only if the 95% CI of m_P - m_RL excludes 0."""
    den, bden = _point(p) - _point(rl), _boots(p, idx) - _boots(rl, idx)
    lo, hi = np.percentile(bden, [2.5, 97.5])
    out = {"denominator": _ci(den, bden), "defined": bool(lo > 0 or hi < 0)}
    if not out["defined"]:
        return out, None
    safe = np.where(np.abs(bden) < 1e-12, np.nan, bden)
    b = (_boots(q, idx) - _boots(rl, idx)) / safe
    b = np.where(np.isnan(b), np.nanmedian(b), b)
    out["B"] = _ci((_point(q) - _point(rl)) / den, b)
    return out, b


def flip_to_parent(acc_q, acc_rl, acc_p) -> np.ndarray:
    """Per problem where P and RL differ in mean correctness by >= 0.5: 1 if Q is closer to P, 0.5 if tied."""
    q, rl, p = (a[0] / a[1] for a in (acc_q, acc_rl, acc_p))
    sel = np.abs(p - rl) >= 0.5 - 1e-9
    gap = np.abs(q - rl) - np.abs(q - p)
    score = np.where(np.abs(gap) < 1e-9, 0.5, (gap > 0).astype(float))
    return np.where(sel, score, np.nan)


def compare_group(data: Dict[str, Dict], variants: Sequence[str], B: int) -> Dict:
    """All metrics of EXPERIMENTS.md 2 for one dataset group.

    Each variant is compared on the samples it shares with RL, P and the noise control (whichever exist).
    One problem-level resample is used for every quantity in a comparison, so differences are paired."""
    res = {}
    for v in variants:
        need = [v] + [x for x in ("rl", "p", "rl_noise_w3") if x in data and x != v]
        keys = sorted(set.intersection(*(set(data[x]) for x in need)))
        if not keys:
            continue
        problems = sorted({k[:2] for k in keys})
        idx = np.random.default_rng(0).integers(0, len(problems), size=(B, len(problems)))
        pp = {x: _per_problem(data[x], keys, problems) for x in need}
        row = {"n_problems": len(problems), "n_samples": len(keys), "metrics": {}}
        lens = {}
        for k in keys:
            lens.setdefault(k[:2], []).append(data[v][k]["length"])
        table = np.full((len(problems), max(map(len, lens.values()))), np.nan)
        for i, p in enumerate(problems):
            table[i, :len(lens[p])] = lens[p]
        median = np.nanmedian if np.isnan(table).any() else np.median
        boots = np.concatenate([median(table[idx[s:s + 500]].reshape(len(idx[s:s + 500]), -1), axis=1)
                                for s in range(0, B, 500)])
        row["median_length"] = _ci(float(np.nanmedian(table)), boots)
        for m in METRICS:
            q = pp[v][m]
            bq = _boots(q, idx)
            out = {"value": _ci(_point(q), bq)}
            for ref, tag in (("rl", "vs_rl"), ("rl_noise_w3", "vs_noise")):
                if ref in pp and ref != v:
                    out[tag] = _ci(_point(q) - _point(pp[ref][m]), bq - _boots(pp[ref][m], idx))
            side, kind, _ = parse_variant(v)
            if side == "rl" and kind != "fp" and "rl" in pp and "p" in pp:
                out["reversion"], b = reversion_index(q, pp["rl"][m], pp["p"][m], idx)
                if b is not None and "rl_noise_w3" in pp and v != "rl_noise_w3":
                    _, bn = reversion_index(pp["rl_noise_w3"][m], pp["rl"][m], pp["p"][m], idx)
                    noise_b = (_point(pp["rl_noise_w3"][m]) - _point(pp["rl"][m])) / out["reversion"]["denominator"][0]
                    out["reversion"]["B_minus_noise"] = _ci(out["reversion"]["B"][0] - noise_b, b - bn)
            row["metrics"][m] = out
        if parse_variant(v)[0] == "rl" and v != "rl" and "rl" in pp and "p" in pp:
            f = flip_to_parent(pp[v]["acc"], pp["rl"]["acc"], pp["p"]["acc"])
            sel = ~np.isnan(f)
            flip = {"n_problems": int(sel.sum())}
            if sel.any():
                w = sel.astype(float)
                nd = (np.nan_to_num(f), w)
                flip["share"] = _ci(_point(nd), _boots(nd, idx))
                if "rl_noise_w3" in pp and v != "rl_noise_w3":
                    ndn = (np.nan_to_num(flip_to_parent(pp["rl_noise_w3"]["acc"], pp["rl"]["acc"], pp["p"]["acc"])), w)
                    flip["vs_noise"] = _ci(_point(nd) - _point(ndn), _boots(nd, idx) - _boots(ndn, idx))
            row["flip_to_parent"] = flip
        res[v] = row
    # Is the RL child hurt more than its parent by the same quantizer? (RL_q - RL) - (P_q - P)
    need = ("rl", "p", "rl_gptq_w3", "p_gptq_w3")
    if all(x in data for x in need):
        keys = sorted(set.intersection(*(set(data[x]) for x in need)))
        if keys:
            problems = sorted({k[:2] for k in keys})
            idx = np.random.default_rng(0).integers(0, len(problems), size=(B, len(problems)))
            pp = {x: _per_problem(data[x], keys, problems) for x in need}
            did = {}
            for m in METRICS:
                est = (_point(pp["rl_gptq_w3"][m]) - _point(pp["rl"][m])) - (_point(pp["p_gptq_w3"][m]) - _point(pp["p"][m]))
                boots = (_boots(pp["rl_gptq_w3"][m], idx) - _boots(pp["rl"][m], idx)) \
                    - (_boots(pp["p_gptq_w3"][m], idx) - _boots(pp["p"][m], idx))
                did[m] = _ci(est, boots)
            res["_rl_minus_p_damage_gptq_w3"] = did
    # E2-A2: is GPTQ's excess over matched noise larger on the RL child than on its parent?
    need = ("rl_gptq_w3", "rl_noise_w3", "p_gptq_w3", "p_noise_w3")
    if all(x in data for x in need):
        keys = sorted(set.intersection(*(set(data[x]) for x in need)))
        if keys:
            problems = sorted({k[:2] for k in keys})
            idx = np.random.default_rng(0).integers(0, len(problems), size=(B, len(problems)))
            pp = {x: _per_problem(data[x], keys, problems) for x in need}
            spec = {}
            for m in METRICS:
                v = [pp[x][m] for x in need]
                est = (_point(v[0]) - _point(v[1])) - (_point(v[2]) - _point(v[3]))
                boots = (_boots(v[0], idx) - _boots(v[1], idx)) - (_boots(v[2], idx) - _boots(v[3], idx))
                spec[m] = _ci(est, boots)
            res["_rl_specific_gptq_w3"] = spec
    return res


NOISE_MARGIN = 0.25                              # E2-A1: a quarter of the parent-to-RL gap


def paired_noise_verdict(diff: Sequence[float]) -> str:
    """diff = (estimate, low, high) of B_GPTQ - B_noise, paired by problem."""
    _, lo, hi = diff
    if lo > 0:
        return "specific: GPTQ reverts more than damage-matched noise"
    if hi < 0:
        return "GPTQ reverts less than damage-matched noise"
    return "noise" if lo >= -NOISE_MARGIN and hi <= NOISE_MARGIN else "inconclusive: add samples"


def kill_go(math: Dict, pair: str) -> Dict:
    """The kill/go rules of EXPERIMENTS.md 2, on MATH-500."""
    out = {}
    w4 = math.get("rl_gptq_w4", {}).get("metrics", {}).get("acc", {}).get("vs_rl")
    if w4:
        est, lo, hi = w4
        out["w4_has_nothing_to_fix"] = {"rl_gptq_w4_minus_rl": w4,
                                        "fires": bool(-est < 0.01 and lo >= -0.024 and hi <= 0.024)}
    g = math.get("rl_gptq_w3", {}).get("metrics", {})
    n = math.get("rl_noise_w3", {}).get("metrics", {})
    if g and n:
        rg, rn = g["acc"].get("reversion", {}), n["acc"].get("reversion", {})
        if "B" in rg and "B_minus_noise" in rg:
            spec = math.get("_rl_specific_gptq_w3", {}).get("acc")
            verdict = paired_noise_verdict(rg["B_minus_noise"])
            if verdict.startswith("specific"):
                if spec is None:
                    verdict = "undecided: p_gptq_w3 and p_noise_w3 are needed to call it RL-specific"
                elif not spec[2] < 0:
                    verdict = "not shown RL-specific: the parent's GPTQ-minus-noise gap is not clearly smaller"
            out["gptq_w3_accuracy_is_noise"] = {"B_gptq": rg["B"], "B_noise": rn["B"], "B_minus_noise": rg["B_minus_noise"],
                                                "rl_minus_p_gptq_vs_noise": spec, "verdict": verdict, "fires": verdict == "noise"}
        else:
            out["gptq_w3_accuracy_is_noise"] = "undefined: P and RL do not differ in accuracy (B has no denominator)"
        if pair == "P2":
            lg, ln = g["length"].get("reversion", {}), n["length"].get("reversion", {})
            if "B" in lg and "B_minus_noise" in lg:
                out["length_reversion_supports_H_erase"] = {
                    "B_gptq": lg["B"], "B_noise": ln["B"], "B_minus_noise": lg["B_minus_noise"],
                    "fires": bool(lg["B"][0] > 0.3 and lg["B_minus_noise"][1] > 0)}
    return out


def compute_metrics(out_dir: str, bootstrap: Optional[int] = None) -> Dict:
    """Grade everything saved under out_dir and write e2_metrics.json. Needs no GPU and no downloads."""
    metas = {}
    for v in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, v, "meta.json")
        if os.path.exists(path):
            metas[v] = _load_json(path, {})
    if not metas:
        raise RuntimeError(f"no variants found under {out_dir}")
    first = next(iter(metas.values()))
    shas: Dict[str, str] = {}
    for v, m in metas.items():
        # k may differ while shards are being extended; everything else must match
        _check_meta(m, {k: x for k, x in first["run"].items() if k not in ("k_math", "k_aime")}, f"{out_dir}/{v}/meta.json")
        if m["stop_ids"] != first["stop_ids"]:
            raise RuntimeError(f"{v}: stop tokens differ between variants")
        for d, s in m["prompt_sha"].items():
            if shas.setdefault(d, s) != s:
                raise RuntimeError(f"{v}/{d}: prompts differ between variants")
    run = first["run"]
    cfg = _load_json(os.path.join(out_dir, "config.json"), {})
    B = bootstrap or cfg.get("bootstrap", 10000)
    if not answers_equal(r"\frac{1}{2}", "0.5") or answers_equal("2", "3"):    # a broken parser fails quietly
        raise RuntimeError("math-verify is installed but not grading correctly (check the antlr4 runtime version)")
    cache: Dict = {}
    versions = sorted({s["transformers"] for m in metas.values() for s in m["sessions"]})
    res = {"run": run, "transformers_versions": versions, "groups": {}}
    if len(versions) > 1:
        print(f"[warn] variants were generated with different transformers versions: {versions}")
    order = [v for v in CORE_VARIANTS + OPTIONAL_VARIANTS if v in metas]
    order += [v for v in metas if v not in order]
    for group, members in GROUPS.items():
        data = {v: load_variant(out_dir, v, members, cache) for v in order}
        data = {v: d for v, d in data.items() if d}
        if not data:
            continue
        table = compare_group(data, list(data), B)
        k = run["k_math"] if group == "math500" else run["k_aime"]
        # complete = every planned batch of every variant present, and all members of the group seen
        done = {v: all(d in metas[v]["n_batches"] and all(os.path.exists(batch_path(out_dir, v, d, i))
                                                          for i in range(metas[v]["n_batches"][d]))
                       for d in members) for v in data}
        res["groups"][group] = {"k": k, "complete": done, "variants": table}
    math = res["groups"].get("math500", {})
    readout = kill_go(math.get("variants", {}), run["pair"])
    done = math.get("complete", {})
    for name, used in (("w4_has_nothing_to_fix", ("rl", "rl_gptq_w4")),
                       ("length_reversion_supports_H_erase", ("rl", "p", "rl_gptq_w3", "rl_noise_w3"))):
        if name in readout:
            readout[name]["complete"] = all(done.get(v, False) for v in used)
    needed = ["rl", "p", "rl_gptq_w3", "rl_noise_w3"]
    noise = readout.get("gptq_w3_accuracy_is_noise")
    if isinstance(noise, dict):
        noise["complete"] = all(done.get(v, False) for v in needed)
        if not noise["complete"]:                # partial runs hold the easiest problems first
            noise.update(verdict="NOT FINAL: MATH-500 incomplete", fires=False)
    if run["smoke"]:
        readout["status"] = "SMOKE RUN: not results"
    elif not all(done.get(v) for v in needed):
        readout["status"] = "NOT FINAL: MATH-500 is incomplete for " + ", ".join(v for v in needed if not done.get(v))
    elif run["n_math"] is not None:
        readout["status"] = f"NOT FINAL: only {run['n_math']} of the MATH-500 problems were run"
    else:
        readout["status"] = "final for MATH-500 primary (rl, p, rl_gptq_w3, rl_noise_w3)"
    # the gate (E2-A1): RL minus parent accuracy on MATH-500, needed before any quantized variant is run
    gap = math.get("variants", {}).get("p", {}).get("metrics", {}).get("acc", {}).get("vs_rl")
    if gap:
        g, lo, hi = -gap[0], -gap[2], -gap[1]
        readout["gate_rl_minus_p_acc"] = {"g": [g, lo, hi], "complete": bool(done.get("rl") and done.get("p")),
                                          "passes": bool(done.get("rl") and done.get("p") and lo > 0),
                                          "k_needed": next((k for k, need in ((4, 0.096), (8, 0.068), (16, 0.048))
                                                            if g >= need), None)}
    if len({m["run"]["k_math"] for m in metas.values()}) > 1:      # unequal sample counts are never final
        readout["status"] = "NOT FINAL: variants were run with different k; extend them all to the largest"
    res["readout"] = readout
    atomic_write(os.path.join(out_dir, "e2_metrics.json"), json.dumps(res, indent=2))
    return res


def format_table(res: Dict) -> str:
    def f(t, d=3):
        return "-" if not t else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
    lines = []
    for group, g in res["groups"].items():
        lines.append(f"== {group} (k={g['k']})")
        for v, row in g["variants"].items():
            if v.startswith("_"):
                continue
            m = row["metrics"]
            lines.append(f"{v:12s} n={row['n_problems']:3d}{'' if g['complete'].get(v) else ' (incomplete)'} "
                         f"acc {f(m['acc']['value'])} | len {f(m['length']['value'], 0)} med {f(row['median_length'], 0)} "
                         f"| cap {m['cap']['value'][0]:.3f} loop {m['loop']['value'][0]:.3f} "
                         f"nobox {m['no_box']['value'][0]:.3f} | markers/1k {f(m['markers_per_1k']['value'], 2)}")
            rv = {k: m[k].get("reversion", {}) for k in ("acc", "length")}
            if rv["acc"]:
                lines.append(f"{'':12s} B_acc {f(rv['acc'].get('B'))} B_len {f(rv['length'].get('B'))} "
                             f"| flip-to-parent {f(row.get('flip_to_parent', {}).get('share'))} "
                             f"| acc - noise {f(m['acc'].get('vs_noise'))}")
    lines.append("readout: " + json.dumps(res["readout"]))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="E2 generation and metrics")
    ap.add_argument("--config", help="JSON file with E2Config fields")
    ap.add_argument("--steps", default="generate,metrics")
    ap.add_argument("--out", help="out_dir (overrides the config; enough on its own for --steps metrics)")
    ap.add_argument("--worker", default="0/1", help="i/n: this process handles variants[i::n]")
    ap.add_argument("--deadline", type=float, help="unix time after which no new batch is started")
    args = ap.parse_args(argv)
    steps = set(args.steps.split(","))
    fields = _load_json(args.config, {}) if args.config else {}
    if args.config and not fields:
        raise FileNotFoundError(args.config)
    if args.out:
        fields["out_dir"] = args.out
    if "generate" in steps:
        cfg = E2Config(**fields)
        worker, n = (int(x) for x in args.worker.split("/"))
        os.makedirs(cfg.out_dir, exist_ok=True)
        if n == 1:
            atomic_write(os.path.join(cfg.out_dir, "config.json"), json.dumps(asdict(cfg), indent=2))
        run_generate(cfg, worker, n, args.deadline)
    if "metrics" in steps:
        out_dir = fields.get("out_dir") or E2Config(**fields).out_dir
        print(format_table(compute_metrics(out_dir, fields.get("bootstrap"))))


if __name__ == "__main__":
    main()
