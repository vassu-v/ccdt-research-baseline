#!/usr/bin/env python3
"""Offline check of scripts/e1_reversion.py on a tiny random Qwen2 parent/child pair (CPU, about a minute).

Needs torch, transformers, tokenizers, safetensors, numpy, matplotlib. Downloads nothing.
Nothing printed here is a result about a real model.

    python3 scripts/test_e1_toy.py
"""
import json, os, random, sys, tempfile, types
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_reversion as E
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

out = tempfile.mkdtemp(prefix="e1toy_")
words = ["<pad>", "<eos>", "<unk>"] + [f"w{i}" for i in range(297)]
tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
tok.chat_template = "{% for m in messages %}w1 {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}w2{% endif %}"
torch.manual_seed(0)
cfg_m = Qwen2Config(vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, eos_token_id=1, pad_token_id=0, tie_word_embeddings=False)
P = Qwen2ForCausalLM(cfg_m)
with torch.no_grad():
    for p in P.parameters():
        if p.dim() == 2: p.mul_(4)
P.save_pretrained(out + "/parent"); tok.save_pretrained(out + "/parent")
with torch.no_grad():
    for n, p in P.named_parameters():
        if n.endswith("proj.weight"):
            p.add_(0.003 * torch.randn_like(p) * (torch.rand_like(p) < 0.3))
P.save_pretrained(out + "/child"); tok.save_pretrained(out + "/child")

def fake_ds(name, *a, split=None, **k):
    r = random.Random(1)
    txt = lambda n: " ".join(f"w{r.randrange(297)}" for _ in range(n))
    if "wikitext" in name: return {"text": [txt(200) for _ in range(50)]}
    return [dict(problem=txt(8), answer="w5") for _ in range(20)]
sys.modules["datasets"] = types.SimpleNamespace(load_dataset=fake_ds)
import transformers
transformers.AutoTokenizer.from_pretrained = lambda *a, **k: tok


# --- unit checks: the dither control and GPTQ -------------------------------------------------
W = torch.randn(256, 512) * 0.02
d = 0.0005 * torch.sign(torch.randn_like(W))
g = lambda: torch.Generator().manual_seed(7)
_, _, step = E.rtn_int(W, 3, 128)
err = (E.dither_rtn(W, 3, 128, g()) - W) / step
assert abs(err.mean()) < 0.01 and abs(err.var() * 12 - 1) < 0.02, "dither error is not U(-s/2, s/2)"
diff = E.dither_rtn(W + d, 3, 128, g()) - E.dither_rtn(W, 3, 128, g())
assert abs((diff * d).sum() / (d * d).sum() - 1) < 0.05, "dither does not transmit the delta in expectation"
X = torch.randn(4000, 512) @ torch.diag(torch.linspace(0.1, 2, 512))
X += X[:, :1].clone()
H = X.T @ X
rec = lambda Q: float(((Q - W) @ H * (Q - W)).sum())
assert rec(E.gptq_quantize_weight(W, H, 3, 128)) < rec(E.rtn_int(W, 3, 128)[0]), "GPTQ is not better than RTN"

# --- end to end -------------------------------------------------------------------------------
c = dict(parent_id=out + "/parent", child_id=out + "/child", group_size=16, calib_n=8, calib_len=64,
         n_traces=6, max_new_tokens=40, gen_batch_size=4, topk=32, lm_head_chunk=16, bootstrap=200,
         out_dir=out + "/run", dtype="float32",
         tf_variants=("rtn_w8", "rtn_w3", "gptq_w3", "noise_w3", "dither_w3", "mxfp4", "nvfp4",
                      "gptqd_w3", "rtn_w3_inj", "gptq_w3_inj", "fp2", "gptqt_w3"), calib_traces_n=4, noise_seeds=(0, 1), dither_seeds=(0, 1, 2),
         gptqd_seeds=(0, 1))
os.makedirs(out + "/run", exist_ok=True)
json.dump(c, open(out + "/cfg.json", "w"))
E.main(["--config", out + "/cfg.json"])

# --- known answers: a "quantized" child that is exactly the parent, or exactly the child ------
R, P = E.load_record(out + "/run/tf/RL.pt"), E.load_record(out + "/run/tf/P.pt")
edges = E.entropy_deciles(R), np.linspace(-1e9, 1e9, 11)
for Q, want_S, want_rho in ((P, 0.0, 1.0), (R, 1.0, 0.0)):
    a = E.variant_summary(R, P, Q, P, 50, *edges)["all"]
    assert abs(a["S"][0] - want_S) < 1e-3 and abs(a["rho"][0] - want_rho) < 1e-3, a
# --- amendment A3 ------------------------------------------------------------------------------
fs = json.load(open(out + "/run/function_summary.json"))
ro, sm = fs["readout"], fs["summary"]
assert abs(sm["fp2"]["all"]["S"][0] - 1) < 1e-3 and abs(sm["fp2"]["all"]["rho"][0]) < 1e-3, sm["fp2"]["all"]
for name in ("rtn_w3", "gptq_w3"):
    r = ro[name]
    assert r["null_band"]["K"] >= 2 and r["S_injected"] is not None and r["damage_ratio_parent_kl"] > 0, r
assert sm["gptqd_w3_s0"]["all"]["S"] != sm["gptqd_w3_s1"]["all"]["S"], "GPTQ dither seeds are identical"
# with no dither, the GPTQ path is unchanged; with dither it transmits a delta on average
gd = lambda A, s: E.gptq_quantize_weight(A, H, 3, 128, dither_gen=torch.Generator().manual_seed(s))
t = sum(float(((gd(W + d, k) - gd(W, k)) * d).sum()) for k in range(3)) / 3 / float((d * d).sum())
print("dithered GPTQ transmits", round(t, 3), "of a small delta")
# A4: PIVOT needs S inside the null band and the injected control below it, nothing else
mk = lambda v, kl=0.1: {"all": {"S": (v, v, v), "parent_kl": kl}}
fake = {"dither_w3": mk(0.8), "rtn_w3_inj": mk(0.5), **{f"dither_w3_s{i}": mk(v) for i, v in enumerate((0.75, 0.8, 0.85))}}
for S, want in ((0.8, True), (0.3, False), (1.2, False)):
    assert E.apply_a3({**fake, "rtn_w3": mk(S)}, {}, "rtn_w3", False)[1] is want, S
assert not E.apply_a3({**fake, "rtn_w3": mk(0.8), "rtn_w3_inj": mk(0.8)}, {}, "rtn_w3", False)[1]   # cannot detect
assert not E.apply_a3({**fake, "rtn_w3": mk(0.8, 0.2)}, {}, "rtn_w3", False)[1]                     # unmatched damage
E.main(["--config", out + "/cfg.json"])        # second call must resume, not recompute
print("ALL CHECKS PASSED (toy data in", out + ")")
