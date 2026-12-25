# E2 gate: does the RL model beat its parent on MATH-500 here? (planned 2026-12-25; NOT ready to queue)

**Do not queue anything here.** The advisor's review (`review/advisor-2026-12-25-e2-gate.md`) showed the harness is
several times too slow for the free quota. Also on hold: the owner said not to start.

## Cost, from our own E1 log (same child model, float32, batch 8, one T4, Hugging Face `generate`)
- 8 traces (cap 4096) take about 600 s, about 146 ms per decoding step.
- Gate = `rl,p`, MATH-500, k = 4 = about 500 batches, extrapolated at 3000-5000 steps each (assumed):
  **30-50 session hours even on two T4s**, more than one week's quota. Earlier figures (7-11 h, 22 h) were wrong.
- Full E2 (eight variants) is about four times that. It is not feasible as designed.

## Options, none chosen (each needs a written amendment before any `rl,p` data)
1. A faster engine (vLLM or batched static decoding); batch size 16-32. Time 300 fixed steps first.
2. A smaller first stage: fewer MATH-500 problems. Weaker: a small gap then cannot be seen.
3. Lower precision: fp16 failed E1's delta check (A5), so this needs its own check.
4. Stop at E1 and write the diagnostic paper with the ambiguous verdict.

## Fixed now (CPU, toy test)
- Metrics no longer crash when variants have different k; such a run is marked NOT FINAL.
- The readout now reports the gate: g with its interval, whether it passes, and the k it calls for.

## Still open before any E2 GPU run
- A forced full-length memory test with both workers and the parent loaded (needs a `min_new_tokens` field).
- `--force` on the workflow's output download, so a resumed run cannot keep stale files.
- A check that resume through `kernel_sources` really finds the earlier output.
