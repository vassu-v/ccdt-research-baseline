# Advisor: S1 resume (2026-12-23)

**GO**, with `"params": {"stage": "s1", "budget_hours": 4.5, "batch_size": 8}`. Code and notebook unchanged.
`batch_size` is outside the fingerprint, like `budget_hours` (recomputed: `154a048cbdd4` with and without).

## The gate is already decided
- OnQ has 66 correct of 113; start has 0/200. Even if all 87 remaining fail, the gap is 33 points (>= 30: "ok").
- "Forced answer closes half the gap" (33.5 points) holds unless 69+ of the 87 are right (79%; FP16 gets 78% on them).
  So S1_DECISIONS' "termination is the main story; keep the swap, hold training" row is near certain.
- The run is therefore for the OnQ point estimate and the swap inputs s2 needs, not for the gate. Skipping is defensible.

## Resume check (from code and files; not run on Kaggle)
- Committed notebook's three scripts equal those in `results/qr-topic-b-s1/`. Newer `e1_lib.py` is not embedded.
- FP16, start and rotation JSONs match the fingerprint: skipped. A_onq keeps 113 traces, swap_scales 74.
- Text stripping is safe: only an unfinished A_start needs text. `A_start_forced` is restored and unused.
- Bundle builds locally at 541 KB (Kaggle's limit is about 1 MB as far as I know, not checked).
- Prepare and S0 rerun (no `pack.pt`): about 9 min last time, both GPUs idle, counted inside `budget_hours`.

## Time (estimate)
- A_onq: 8 in-flight plus about 79 never-started problems, about 440k tokens at 39-40 tok/s = 3.1-3.3 h;
  with setup 3.5 h (slow case 4.0 h). 4.5 h leaves margin. The session ends early if both queues finish.
- GPU1: A_refit crashes in about 1 min; swap_scales (26 left) about 0.7 h; swap_codes (100) about 2.8 h.
  Expected session 3.5-4 h; worst case 4.5 h. If T4 x2 counts once (unverified), about 14.5 of 30 h used by this work.
- `batch_size 8` avoids the 16 -> 8 out-of-memory restart, which discarded in-flight rows (about 15-20 min per arm).

## Risks and waste
- **s2_swap stays blocked after this run**: it requires `A_refit.json`, which unchanged code never produces.
- The pulled outputs overwrite `results/` with text-less copies of restored traces. Full text stays in `e8f9d7e`. Logs are replaced too.
- A_onq `gen_seconds` will cover only this session, so s2's projected hours will come out too low.
- Swap partial: 0/74 correct with OnQ scales on start codes. Partial and length-biased; not a result.
- swap_codes using the time beside A_onq is useful (s2 needs it). If it loops to the cap it can use up to 4.5 h.

## Why decoding is slow (code read; not profiled)
- `_take_cache` calls `DynamicCache.update` on empty layers; in transformers 5.27.1 that is `torch.cat`, a full copy.
  The model's own `update` copies again: **two full cache copies per token**, plus copies at refill and row removal.
  At batch 8 and 5k tokens the cache is about 4.6 GB (assumes 28 layers, 8 KV heads, head dim 128).
- Fix in a new wrapper (e.g. `scripts/fast_gen.py`), patching `L._take_cache` to assign `layer.keys/values` directly:
  removes one copy. Next step: a preallocated cache layer that writes in place (about 9 GB at batch 8 x 10k).
  Speedup unmeasured; check greedy tokens match and time 500 steps before relying on it.

## The refit crash
- `torch.linalg.solve` found no kernel for the T4 in this torch 2.11+cu130 build. Likely the batched solver backend
  was built without that architecture (inference). GPTQ's Cholesky ran on the same machine.
- Safest fix: solve on CPU in float64 (`torch.linalg.solve(A.cpu(), rhs.cpu())`); the systems are small.
  Do it by patching `torch.linalg.solve` from the wrapper, not by editing `s1_run.py`.
- The wrapper must (a) produce `A_refit.json` under S1's fingerprint via `s1_run.worker`, and (b) cover s2's own
  refit arms. s2 workers are launched with `script=s2_swap.__file__`, so point that at the wrapper or they run unpatched.
  Embed it in the S2 notebook and test on CPU first. This can ride at the start of the s2 session.

## What changed
- Not queued. The gate is decided by bound, so the resume would buy only a point estimate for about 4 h of shared quota.
- Next: fix decode speed and the refit solve on CPU first; then one session finishes the recovered arm, refit and swaps.
