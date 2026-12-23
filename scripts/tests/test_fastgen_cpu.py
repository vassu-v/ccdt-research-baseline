"""fastgen.generate_continuous against e1_lib.generate_continuous on tiny random models, on CPU."""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402
import torch  # noqa: E402

import e1_lib as L  # noqa: E402
import fastgen as F  # noqa: E402


def qwen3(tok):
    """The target architecture (grouped KV heads, q/k norms), tiny and random."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(1)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, attn_implementation="sdpa")
    return Qwen3ForCausalLM(cfg).eval()


def run(fn, model, tok, reqs, temperature, batch, eos=None, loop_stop=True):
    """Outputs in finishing order, and every step's logits."""
    out, logits, real = [], [], L.sample_logits

    def spy(x, *a):
        logits.append(x.clone())
        return real(x, *a)

    L.sample_logits = spy
    try:
        n = fn(model, tok, reqs, temperature, 0.95, batch, 7, out.append, eos_ids=eos, loop_stop=loop_stop)
    finally:
        L.sample_logits = real
    assert n == len(reqs) == len(out)
    return out, logits


def requests(tok, n=23):
    """Short and long prompts and budgets mixed, so refills pad on both sides and trimming happens."""
    lens = [3, 40, 7, 5, 90, 4, 12, 3, 60]
    return [dict(key=i, prompt=L.build_prompt(tok, "x" * lens[i % len(lens)] + str(i)),
                 max_new=2 + (i * 29) % 67) for i in range(n)]


def count_calls(cls, name, seen):
    real = getattr(cls, name)

    def f(self, *a):
        before = (self.lo, self.hi)
        real(self, *a)
        seen.append((name, before, (self.lo, self.hi), a))

    setattr(cls, name, f)
    return lambda: setattr(cls, name, real)


def test_equivalence(model, tok, slack):
    reqs, seen, old = requests(tok), [], F.SLACK
    undo = [count_calls(F.Window, n, seen) for n in ("move", "append", "keep")]
    F.SLACK = slack
    try:
        # a few ordinary characters as extra end-of-sequence ids, so rows also end by "stop" and at prefill
        for temperature, eos in ((0.0, None), (0.0, set(range(10, 16))), (0.6, None), (1.0, set(range(10, 14)))):
            for batch in (1, 4, 6):
                a, la = run(L.generate_continuous, model, tok, reqs, temperature, batch, eos)
                b, lb = run(F.generate_continuous, model, tok, reqs, temperature, batch, eos)
                assert a == b, (temperature, batch, [(x, y) for x, y in zip(a, b) if x != y][:2])
                assert len(la) == len(lb) and all(x.shape == y.shape and torch.allclose(x, y, atol=1e-4)
                                                  for x, y in zip(la, lb)), (temperature, batch)
    finally:
        F.SLACK = old
        for u in undo:
            u()
    moves = [s for s in seen if s[0] == "move"]
    assert slack > 3 or any(s[2][0] < s[1][0] for s in moves), "window never moved back"
    assert any(s[0] == "keep" and s[3][1] > 0 for s in seen), "no column trim"
    assert any(s[0] == "append" and s[3][0] and s[2][0] < s[1][0] for s in seen), "no refill left padding old rows"


def test_loop_stop_length_deadline(model, tok):
    real = L.is_hard_loop
    L.is_hard_loop = lambda ids: len(ids) >= 512                # the random model need not loop by itself
    try:
        reqs = [dict(key=i, prompt=L.build_prompt(tok, str(i)), max_new=m) for i, m in enumerate((600, 300, 9))]
        a, _ = run(L.generate_continuous, model, tok, reqs, 0.0, 2)
        b, _ = run(F.generate_continuous, model, tok, reqs, 0.0, 2)
    finally:
        L.is_hard_loop = real
    assert a == b and {r["finish_reason"] for r in b} >= {"loop_stop", "length"}, [r["finish_reason"] for r in b]
    out = []
    n = F.generate_continuous(model, tok, reqs, 0.0, 1.0, 2, 0, out.append, deadline=time.time() - 1,
                              log=lambda *_: None)
    assert n == 0 and not out
    assert F.generate_continuous(model, tok, [], 0.0, 1.0, 2, 0, out.append) == 0


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        md = os.path.join(tmp, "tiny")
        fakes.make_model(md)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(md)
        qwen2 = AutoModelForCausalLM.from_pretrained(md, attn_implementation="sdpa").eval()
        for name, model in (("qwen2", qwen2), ("qwen3", qwen3(tok))):
            for slack in (512, 3):
                test_equivalence(model, tok, slack)
            test_loop_stop_length_deadline(model, tok)
            print("ok fastgen = e1_lib:", name)
    print("all tests passed")
