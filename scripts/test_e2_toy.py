#!/usr/bin/env python3
"""Offline check of scripts/e2_generate.py on a tiny random Qwen2 parent/child pair (CPU, a few minutes).

Needs torch, transformers, tokenizers, safetensors, numpy, math-verify. Downloads nothing.
Nothing printed here is a result about a real model.

    python3 scripts/test_e2_toy.py
"""
import glob, json, os, random, shutil, sys, tempfile, types
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_reversion as E
import e2_generate as G
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers


def raises(fn, text):
    try:
        fn()
    except Exception as e:
        assert text in str(e), f"wrong error: {e}"
        return
    raise AssertionError(f"expected an error containing {text!r}")


# --- grading ----------------------------------------------------------------------------------
SAME = [(r"\frac{1}{2}", "0.5"), (r"\frac{1}{2}", r"\dfrac{1}{2}"), (r"2\sqrt{3}", r"\sqrt{12}"),
        (r"\frac{\sqrt{2}}{2}", r"\frac{1}{\sqrt{2}}"), (r"\left( 3, \frac{\pi}{2} \right)", r"(3,\pi/2)"),
        (r"10{,}080", "10080"), ("10,080", "10080"),
        (r"10,\!080", "10080"), ("58,500", r"\, 58,500 \,"), (r"\$32,\!348", "32348"), (r"15\mbox{ cm}^2", "15"), (r"90^\circ", "90"), ("052", "52"), ("p - q", "p-q"),
        (r"\text{Evelyn}", r"\text{Evelyn}"), ("(x-1)^2", "x^2-2x+1"), ("5", "x=5"), ("1,2", "2, 1"),
        (r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}", r"\begin{pmatrix}1\\2\end{pmatrix}"), ("204", "204.0")]
DIFFERENT = [("[1,2)", "(1,2)"), (r"3\sqrt{13}", r"3\sqrt{14}"), (r"\frac{1}{3}", "0.333"), (r"\infty", r"-\infty"),
             ("52", "53"), ("(3,4)", "(4,3)"), (r"\frac{1}{2}", "2"), ("7", r"\text{seven apples}")]
for gold, pred in SAME:
    assert G.answers_equal(gold, pred), ("should match", gold, pred)
for gold, pred in DIFFERENT:
    assert not G.answers_equal(gold, pred), ("should differ", gold, pred)
assert G.grade(r"so \boxed{3} no, \boxed{\frac{1}{2}}.", "0.5") == (True, True), "the last box counts"
assert G.grade(r"\boxed{\frac{1}{2}} then \boxed{3}", "0.5") == (False, True)
assert G.grade("the answer is 0.5", "0.5") == (False, False), "no box is wrong and counted"
assert G.grade(r"\boxed{\frac{1}{2}", "0.5") == (False, False), "a truncated box is wrong"
assert G.has_loop("Start. " + "I should check again. " * 20) and not G.has_loop("".join(f"step {i}. " for i in range(200)))
assert G.has_loop("x" + "0" * 300)
assert len(G.MARKER_RE.findall("Wait, hmm. Alternatively, but wait... Hmmm. Waiting is not one.")) == 5
assert G.parse_variant("rl_gptq_w3") == ("rl", "gptq", 3) and G.parse_variant("p") == ("p", "fp", 0)
assert G.parse_variant("rl_nvfp4") == ("rl", "nvfp4", 4)
raises(lambda: G.parse_variant("rl_awq_w4"), "bad variant")
print("grading and parsing checks passed")

# --- toy models and data ----------------------------------------------------------------------
out = tempfile.mkdtemp(prefix="e2toy_")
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
P.save_pretrained(out + "/parent")
with torch.no_grad():
    for n, p in P.named_parameters():
        if n.endswith("proj.weight"):
            p.add_(0.01 * torch.randn_like(p) * (torch.rand_like(p) < 0.3))
P.save_pretrained(out + "/child")
# extra stop ids in the child only: some rows then stop early, and both models must use the same set
with open(out + "/child/generation_config.json", "w") as f:
    json.dump({"eos_token_id": [1] + list(range(250, 262)), "temperature": 1.7, "top_k": 3}, f)

def fake_ds(name, *a, split=None, revision=None, **k):
    r = random.Random(sum(map(ord, name)))
    txt = lambda n: " ".join(f"w{r.randrange(297)}" for _ in range(n))
    if "wikitext" in name: return {"text": [txt(200) for _ in range(50)]}
    if "MATH" in name:
        return [dict(problem=txt(4 + i), answer="5", level=str(1 + i % 3), unique_id=f"m{i}") for i in range(6)]
    if name.endswith("aime24"):
        return [dict(id=i, problem=txt(6), solution=str(10 + i), url="") for i in range(3)]
    return [dict(id=str(i), problem=txt(6), answer=str(20 + i)) for i in range(3)]
sys.modules["datasets"] = types.SimpleNamespace(load_dataset=fake_ds)
transformers.AutoTokenizer.from_pretrained = lambda *a, **k: tok

ALL = list(G.CORE_VARIANTS + G.OPTIONAL_VARIANTS)
base = dict(parent_id=out + "/parent", child_id=out + "/child", variants=ALL, k_math=2, k_aime=3, n_math=5,
            max_new_tokens=24, batch_size=4, group_size=16, calib_n=8, calib_len=64, bootstrap=200,
            dtype="float32", smoke=True)

def write_cfg(name, **kw):
    c = dict(base, out_dir=f"{out}/{name}", **kw)
    path = f"{out}/{name}.json"
    json.dump(c, open(path, "w"))
    return path, c["out_dir"]

def all_records(run_dir, variant):
    files = sorted(glob.glob(f"{run_dir}/{variant}/*.jsonl.gz"))
    return [r for f in files for r in G.read_batch(f)]

# --- end to end, every variant ----------------------------------------------------------------
path, run = write_cfg("run")
G.main(["--config", path])
n_expected = 5 * 2 + 3 * 3 + 3 * 3
for v in ALL:
    recs = all_records(run, v)
    assert len(recs) == n_expected and len({(r["problem_id"], r["sample"]) for r in recs}) >= 5 * 2, (v, len(recs))
    assert all(r["n_gen"] <= 24 and (r["capped"] is False or r["n_gen"] == 24) for r in recs), v
metas = {v: json.load(open(f"{run}/{v}/meta.json")) for v in ALL}
assert len({json.dumps([m["run"], m["prompt_sha"], m["stop_ids"]], sort_keys=True) for m in metas.values()}) == 1
assert metas["rl"]["stop_ids"] == [1] + list(range(250, 262))
assert any(not r["capped"] for v in ALL for r in all_records(run, v)), "no row stopped early"
sha = {v: metas[v]["weights_sha"][0] for v in ALL}
assert sha["rl"] != sha["p"] and len({sha[v] for v in ALL if v.startswith("rl")}) == sum(v.startswith("rl") for v in ALL)
assert sha["p_gptq_w3"] not in (sha["p"], sha["rl_gptq_w3"])
res = json.load(open(run + "/e2_metrics.json"))
assert res["readout"]["status"].startswith("SMOKE") and set(res["groups"]) == {"math500", "aime"}
assert res["groups"]["aime"]["variants"]["rl"]["n_problems"] == 6
assert all(res["groups"]["math500"]["complete"].values())
assert all(metas[v]["parent_template_matches"] for v in ALL)

# --- resume: only the missing batches are redone, and they come out identical ------------------
lost = [G.batch_path(run, "rl_gptq_w3", "math500", 1), G.batch_path(run, "p", "aime25", 0),
        G.batch_path(run, "rl_noise_w3", "math500", 2)]
before = {f: G.read_batch(f) for f in lost}
stamps = {f: os.stat(f).st_mtime_ns for f in glob.glob(run + "/*/*.gz") if f not in lost}
for f in lost:
    os.remove(f)
G.main(["--config", path, "--steps", "generate"])
for f in lost:
    assert G.read_batch(f) == before[f], f"resumed batch differs: {f}"
assert all(os.stat(f).st_mtime_ns == t for f, t in stamps.items()), "a finished batch was rewritten"

# --- same sampling in any order and on any worker ----------------------------------------------
path2, run2 = write_cfg("run2", variants=["rl_rtn_w3", "p", "rl"])
G.main(["--config", path2, "--steps", "generate", "--worker", "1/2"])
assert sorted(os.listdir(run2)) == ["p"]
G.main(["--config", path2, "--steps", "generate", "--worker", "0/2"])
assert sorted(os.listdir(run2)) == ["p", "rl", "rl_rtn_w3"]
for v in ("rl", "p", "rl_rtn_w3"):
    assert all_records(run2, v) == all_records(run, v), f"{v} depends on run order"

# --- time budget, and refusing to mix settings --------------------------------------------------
path3, run3 = write_cfg("run3", variants=["rl", "p"])
info = G.run_generate(G.E2Config(**json.load(open(path3))), deadline=0.0)
assert info == {"complete": False, "missing": 2 * (4 + 3 + 3)} and not glob.glob(run3 + "/*/*.gz"), info
changed, _ = write_cfg("run", temperature=0.9)
raises(lambda: G.main(["--config", changed, "--steps", "generate"]), "temperature")
write_cfg("run")

# --- metrics with known answers ------------------------------------------------------------------
def synthetic(name, correct, lengths, smoke=False, pair="P1", n_math=None):
    """correct[variant][problem] = number of right answers out of k = 4."""
    d = f"{out}/{name}"
    run_fields = dict(metas["rl"]["run"], smoke=smoke, pair=pair, k_math=4, n_math=n_math)
    for v, per_problem in correct.items():
        recs = [dict(problem_id=f"m{i}", sample=s, answer="7", level=1, n_gen=lengths[v][i], capped=False,
                     text=("Wait. " if s == 0 else "") + (r"\boxed{7}" if s < c else r"\boxed{8}"))
                for i, c in enumerate(per_problem) for s in range(4)]
        G.atomic_write(G.batch_path(d, v, "math500", 0), "".join(json.dumps(r) + "\n" for r in recs))
        G.atomic_write(f"{d}/{v}/meta.json", json.dumps(dict(
            run=run_fields, stop_ids=[1], prompt_sha={"math500": "x"}, n_batches={"math500": 1},
            sessions=[{"transformers": "0"}])))
    return d

rng = np.random.default_rng(0)
n = 200
rl = np.where(rng.random(n) < 0.8, 4, 1)
p = np.where((rl == 4) & (rng.random(n) < 0.4), 0, rl)          # P is worse than RL on a known subset
half = np.where(np.arange(n) % 2 == 0, p, rl)                   # half-way between the two
len_rl, len_p = rng.integers(900, 1100, n), rng.integers(1900, 2100, n)
correct = {"rl": rl, "p": p, "rl_gptq_w3": p, "rl_noise_w3": rl, "rl_rtn_w3": half, "rl_gptq_w4": rl,
           "p_gptq_w3": p, "p_noise_w3": p}
lengths = {v: {"p": len_p, "p_gptq_w3": len_p, "rl_gptq_w3": len_p, "rl_rtn_w3": (len_rl + len_p) // 2}.get(v, len_rl).tolist()
           for v in correct}
d = synthetic("syn", correct, lengths)
res = G.compute_metrics(d, 2000)
t = res["groups"]["math500"]["variants"]
def near(a, b, tol=1e-9): return abs(a - b) < tol
assert near(t["rl"]["metrics"]["acc"]["value"][0], rl.sum() / (4 * n))
g, noise, rtn = (t[v]["metrics"] for v in ("rl_gptq_w3", "rl_noise_w3", "rl_rtn_w3"))
assert near(g["acc"]["reversion"]["B"][0], 1.0) and near(g["length"]["reversion"]["B"][0], 1.0)
assert near(noise["acc"]["reversion"]["B"][0], 0.0) and near(noise["length"]["reversion"]["B"][0], 0.0)
assert 0.3 < rtn["acc"]["reversion"]["B"][0] < 0.7 and near(rtn["length"]["reversion"]["B"][0], 0.5, 0.01)
assert near(g["acc"]["reversion"]["B_minus_noise"][0], 1.0) and g["acc"]["reversion"]["B_minus_noise"][1] > 0.99
assert near(t["rl_gptq_w3"]["flip_to_parent"]["share"][0], 1.0) and near(t["rl_noise_w3"]["flip_to_parent"]["share"][0], 0.0)
assert t["rl_gptq_w3"]["flip_to_parent"]["n_problems"] == int((np.abs(p - rl) >= 2).sum())
assert near(g["markers_per_1k"]["value"][0], 1000.0 * n / (4 * len_p.sum()))
med = t["rl_gptq_w3"]["median_length"]
assert near(med[0], float(np.median(len_p))) and med[1] <= med[0] <= med[2]
assert near(g["cap"]["value"][0], 0.0) and near(g["no_box"]["value"][0], 0.0)
did = t["_rl_minus_p_damage_gptq_w3"]["acc"]
assert near(did[0], (p.sum() - rl.sum()) / (4 * n)) and did[2] < 0
ro = res["readout"]
assert ro["w4_has_nothing_to_fix"]["complete"] is True
assert ro["status"].startswith("final") and ro["w4_has_nothing_to_fix"]["fires"] is True
assert ro["gptq_w3_accuracy_is_noise"]["fires"] is False
assert ro["gptq_w3_accuracy_is_noise"]["verdict"].startswith("specific"), ro["gptq_w3_accuracy_is_noise"]
# a flat extra loss on parent and child alike is not RL-specific
hit = np.zeros(n, bool)
hit[np.where((rl == 4) & (p == 4))[0][::3]] = True               # both right before, both lose the same
d = synthetic("syn_damage", dict(correct, rl_gptq_w3=np.where(hit, 0, rl), p_gptq_w3=np.where(hit, 0, p), p_noise_w3=p),
              dict(lengths, rl_gptq_w3=lengths["rl"]))
v = G.compute_metrics(d, 2000)["readout"]["gptq_w3_accuracy_is_noise"]["verdict"]
assert v.startswith("not shown RL-specific"), v
gate = ro["gate_rl_minus_p_acc"]
assert gate["passes"] and abs(gate["g"][0] - (rl.sum() - p.sum()) / (4 * n)) < 1e-9 and gate["k_needed"] == 4, gate
# variants at different k load, and are never final
dk = synthetic("syn_k", correct, lengths)
meta = json.load(open(f"{dk}/rl/meta.json")); meta["run"]["k_math"] = 8
json.dump(meta, open(f"{dk}/rl/meta.json", "w"))
assert G.compute_metrics(dk, 200)["readout"]["status"].startswith("NOT FINAL: variants were run with different k")
# a quantizer that behaves like the noise control reads as noise; no P-RL gap leaves B undefined
d = synthetic("syn_noise", dict(correct, rl_gptq_w3=rl), dict(lengths, rl_gptq_w3=lengths["rl"]))
assert G.compute_metrics(d, 2000)["readout"]["gptq_w3_accuracy_is_noise"]["fires"] is True
assert G.paired_noise_verdict([0.0, -0.5, 0.5]).startswith("inconclusive")
assert G.paired_noise_verdict([0.0, -0.1, 0.1]) == "noise" and G.paired_noise_verdict([0.4, 0.2, 0.6]).startswith("specific")
m = json.load(open(f"{run}/noise_match_w3.json"))
assert 0.95 <= m["ratio"] <= 1.05 and json.load(open(f"{run}/rl_noise_w3/meta.json"))["noise_match"] == m, m
print("noise amplitude matched:", round(m["amplitude"], 3), "ratio", round(m["ratio"], 3))
d = synthetic("syn_flat", dict(correct, p=rl), lengths)
r = G.compute_metrics(d, 2000)
assert str(r["readout"]["gptq_w3_accuracy_is_noise"]).startswith("undefined")
assert r["groups"]["math500"]["variants"]["rl_gptq_w3"]["metrics"]["acc"]["reversion"]["defined"] is False
# P2 length rule
d = synthetic("syn_p2", correct, lengths, pair="P2")
assert G.compute_metrics(d, 2000)["readout"]["length_reversion_supports_H_erase"]["fires"] is True
# a subset of MATH-500 or a partial run is never reported as final
assert G.compute_metrics(synthetic("syn_sub", correct, lengths, n_math=50), 200)["readout"]["status"].startswith("NOT FINAL")
os.remove(G.batch_path(d, "rl_noise_w3", "math500", 0))
assert G.compute_metrics(d, 200)["readout"]["status"].startswith("NOT FINAL")
# different prompts between variants are refused
m = json.load(open(d + "/p/meta.json")); m["prompt_sha"]["math500"] = "y"
json.dump(m, open(d + "/p/meta.json", "w"))
raises(lambda: G.compute_metrics(d, 200), "prompts differ")

print("ALL CHECKS PASSED (toy data in", out + ")")
