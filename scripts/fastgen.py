"""e1_lib.generate_continuous with a preallocated KV cache: a drop-in, same arguments and results.

The original rebuilds a DynamicCache at every token, which concatenates the whole cache (twice). Here
each layer has one buffer of (batch, kv heads, capacity, head dim); a step writes one column and hands
the model a view of the filled window [lo, hi). Refills, row removal and trimming of shared left
padding move data inside the buffers. Batching, stop rules, masks, positions and the order of random
draws are the original's. e1_lib.py itself is not changed (S1's fingerprint covers it).

Memory is taken up front: batch x (longest prompt + max_new + SLACK) positions per layer. Too large a
batch raises torch.cuda.OutOfMemoryError at the first refill, which s1_run.generate_into answers by
halving the batch.
"""
from __future__ import annotations

import inspect
import time
from typing import Callable, List, Optional

import torch
from transformers import Cache, DynamicLayer

import e1_lib as L

SLACK = 512          # spare positions: the window slides right and is moved back when it reaches the end


class Window:
    """The filled columns [lo, hi) of every layer's buffers; rows 0..n-1 are the active sequences."""

    def __init__(self, slots: int, cap: int):
        self.slots, self.cap = slots, cap
        self.lo = self.hi = 0
        self.layers: List[BufferLayer] = []
        self.cache: Optional[Cache] = None

    def build(self, nkv):
        self.layers = [BufferLayer(self, k, v) for k, v in nkv]
        self.cache = Cache(layers=self.layers)

    def buffers(self):
        for layer in self.layers:
            yield layer.buf_k
            yield layer.buf_v

    def move(self, n: int, new_lo: int):
        """Shift rows 0..n-1 so that the window starts at new_lo (source and target may overlap)."""
        width = self.hi - self.lo
        if new_lo != self.lo and n:
            for b in self.buffers():
                for r in range(n):
                    b[r, :, new_lo:new_lo + width] = b[r, :, self.lo:self.hi].clone()
        self.lo, self.hi = new_lo, new_lo + width

    def append(self, n: int, nkv):
        """Add rows n.. from a prefill cache, left padding the narrower side with zeros."""
        if not self.layers:
            self.build(nkv)
        k_new, w = nkv[0][0].shape[0], nkv[0][0].shape[2]
        if not n:
            self.lo = self.hi = 0
        width = self.hi - self.lo
        length = max(width, w)
        assert n + k_new <= self.slots and length <= self.cap, (n, k_new, length, self.slots, self.cap)
        if not n:
            self.hi = length
        elif length > width:
            pad = length - width
            if self.lo < pad:
                self.move(n, pad)
            self.lo -= pad
            for b in self.buffers():
                b[:n, :, self.lo:self.lo + pad] = 0
        for i, layer in enumerate(self.layers):
            for b, new in zip((layer.buf_k, layer.buf_v), nkv[i]):
                b[n:n + k_new, :, self.lo:self.hi - w] = 0
                b[n:n + k_new, :, self.hi - w:self.hi] = new
            nkv[i] = None

    def keep(self, keep: List[int], cut: int):
        """Keep these rows (ascending), in order, and drop `cut` leading columns."""
        self.lo += cut
        for b in self.buffers():
            for new, old in enumerate(keep):
                if new != old:                      # ascending: row `old` has not been overwritten yet
                    b[new, :, self.lo:self.hi] = b[old, :, self.lo:self.hi]

    def start_step(self, n: int):
        if self.hi == self.cap:
            self.move(n, 0)
        assert self.hi < self.cap, "KV buffer full"
        for layer in self.layers:
            layer.end = self.hi


class BufferLayer(DynamicLayer):
    """One layer's cache as transformers sees it: update() writes in place and returns a view."""

    def __init__(self, win: Window, k: torch.Tensor, v: torch.Tensor):
        super().__init__()
        self.win, self.end = win, 0
        self.dtype, self.device = k.dtype, k.device
        self.buf_k, self.buf_v = (x.new_zeros(win.slots, x.shape[1], win.cap, x.shape[3]) for x in (k, v))
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        n, _, q, _ = key_states.shape
        lo, hi = self.win.lo, self.end + q
        self.buf_k[:n, :, self.end:hi] = key_states
        self.buf_v[:n, :, self.end:hi] = value_states
        self.end = hi
        return self.buf_k[:n, :, lo:hi], self.buf_v[:n, :, lo:hi]

    def get_seq_length(self):
        return self.end - self.win.lo

    def get_mask_sizes(self, query_length):
        return self.get_seq_length() + query_length, 0


@torch.no_grad()
def generate_continuous(model, tok, requests: List[dict], temperature: float, top_p: float,
                        batch_size: int, seed: int, on_finish: Callable[[dict], None],
                        eos_ids: Optional[set] = None, loop_stop: bool = True,
                        deadline: Optional[float] = None, log: Callable = print) -> int:
    """Same contract as e1_lib.generate_continuous."""
    device = next(model.parameters()).device
    params = inspect.signature(model.forward).parameters
    cache_arg = "cache" if "cache" in params else "past_key_values"
    last_only = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
    eos_ids = set(eos_ids or [])
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
    queue = [dict(r, ids=tok(r["prompt"], add_special_tokens=False).input_ids) for r in requests]
    if not queue:
        return 0
    win = Window(min(batch_size, len(queue)), max(len(r["ids"]) + r["max_new"] for r in queue) + SLACK)
    rows: List[dict] = []
    mask, last = None, None
    done, step, t0, n_tok = 0, 0, time.time(), 0

    def finish(r, reason):
        nonlocal done
        done += 1
        on_finish({"key": r["key"], "text": tok.decode(r["out"], skip_special_tokens=False),
                   "token_ids": r["out"], "finish_reason": reason})

    def accept(r, t) -> bool:
        if t in eos_ids:
            finish(r, "stop")
            return False
        r["out"].append(t)
        if len(r["out"]) >= r["max_new"]:
            finish(r, "length")
            return False
        if loop_stop and len(r["out"]) % 256 == 0 and L.is_hard_loop(r["out"]):
            finish(r, "loop_stop")
            return False
        return True

    while queue or rows:
        if deadline is not None and time.time() > deadline:
            log(f"  deadline reached with {done}/{len(requests)} finished")
            break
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
            nkv = L._cache_tensors(L._out_cache(out))
            first = L.sample_logits(out.logits[:, -1], temperature, top_p, gen)
            del out
            keep = [i for i, (r, t) in enumerate(zip(new, first.tolist())) if accept(r, t)]
            if keep:
                idx = torch.tensor(keep, device=device)
                L._index_cache(nkv, idx)
                nm, nl = m[idx], first[idx]
                win.append(len(rows), nkv)
                if rows:
                    length = max(mask.shape[1], nm.shape[1])
                    mask = torch.nn.functional.pad(mask, (length - mask.shape[1], 0))
                    nm = torch.nn.functional.pad(nm, (length - nm.shape[1], 0))
                    mask, last = torch.cat([mask, nm]), torch.cat([last, nl])
                else:
                    mask, last = nm, nl
                rows += [new[i] for i in keep]
            del nkv
            if not rows:
                continue

        # one decode step for all active rows
        mask = torch.nn.functional.pad(mask, (0, 1), value=1)
        pos = mask.sum(-1, keepdim=True) - 1
        win.start_step(len(rows))
        out = model(input_ids=last.unsqueeze(1), attention_mask=mask, position_ids=pos,
                    use_cache=True, **{cache_arg: win.cache})
        win.hi += 1
        last = L.sample_logits(out.logits[:, -1], temperature, top_p, gen)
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
                win.keep(keep, cut)
            else:
                mask = last = None                        # the next refill restarts the window
        if step % 500 == 0:
            log(f"  step {step}: {done}/{len(requests)} done, {n_tok / (time.time() - t0):.0f} tok/s")
    return done
