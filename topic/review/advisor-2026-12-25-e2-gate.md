# Advisor check: E2 gate plan (2026-12-25, before any GPU time)

**Verdict: do not queue step 0 as written, and do not queue step 1.** The repo's own E1 log puts step 1 far above
the plan's 14 h stop rule. Nothing was run on a GPU or Kaggle. Toy checks ran on CPU.

## Blocking

**1. Cost is several times too low** (`topic/E2_GATE_PLAN.md:8,10-12`, `kaggle/topic-a-e2.json:18`).
- Measured (`results/qr-topic-a-e1-reversion/*.log`): DeepScaleR, float32, batch 8, HF `generate`, T4. 64 traces took
  4797 s, about 600 s per batch at cap 4096: about 146 ms per step, 34 tok/s.
- Step 1 is 252 batches per variant. Extrapolated at 3000-5000 steps per batch (assumed): **30-50 h per variant**,
  so 30-50 session hours with two T4s, not 7-11. Even k=1 is about 8-13 h.
- Fix: re-plan before any run. Time a fixed ~300 steps at batch 8 and 16, then choose among a faster engine (vLLM),
  lower precision or a smaller first stage. Each needs a written amendment (A5 is why float32 is used).

**2. The length check need not reach full length** (`kaggle/topic-a-e2-lencheck.json`, `scripts/e2_generate.py:227-230`).
- `generate` stops when all 8 samples emit EOS. Peak memory is then measured at the longest of 8 random problems.
- Fix: add `min_new_tokens: int = 0` to `E2Config`, pass it to `generate`, add it to `RUN_FIELDS`, and set 8192 in the
  check through `E2_OVERRIDES`. Project cost from seconds per step, not tok/s of one mixed-level batch.
- Computed, not measured: KV cache 3.8 GB at batch 8 x 8350 plus about 7 GB weights. It should fit a 15.8 GB T4.

**3. The check uses one GPU and never loads the parent** (`lencheck.json:12`, notebook cell 4 line 3).
- Two-worker code is right: `n = min(N_GPU, len(variants))`, one GPU each, so `rl,p` uses both.
- But with `rl` alone, the first test of two workers would be the long run. The plan also skips the smoke config.
- Fix: `E2_VARIANTS="rl,p"` in the check, and confirm the printed GPU list shows two T4s (E1's log prints one name).

**4. Raising k can make the metrics crash** (`scripts/e2_generate.py:332-337`, `:710`).
- Confirmed on synthetic data: first meta alphabetically (`p`) at k=4 and `rl` at k=8 raises "different settings".
  The reverse order passes, and the header then reports the first variant's k for all.
- This happens when E2-A2 picks k=8 or 16 and any variant is not yet extended, including a time-budget stop.
- Fix: in `compute_metrics`, compare run settings without `k_math`/`k_aime`, report k per variant, and mark unequal k
  as NOT FINAL. In the plan, say every later shard must set `E2_OVERRIDES={"k_math":K}` (no env variable for k).

**5. A resumed download can keep stale files** (`.github/workflows/kaggle.yml:104`).
- The CLI (2.2.6 read) skips a file when the local copy is newer and not smaller. A fresh checkout is always newer.
  With the same slug, updated `meta.json` or `e2_metrics.json` can be lost. E1 smoke already hit skipped files.
- Fix: add `--force`.

**6. The go rule is not in the printed output** (`scripts/e2_generate.py:669-690`, `:794-806`).
- With `rl,p` the readout says only "NOT FINAL ... rl_gptq_w3, rl_noise_w3".
- g is computable: `g = -groups.math500.variants.p.metrics.acc.vs_rl` in `e2_metrics.json` (swap the CI ends);
  require `complete.rl` and `complete.p`.
- Fix: add a `p_minus_rl` readout entry with CI, completeness and the chosen k. State that "excludes 0" means g > 0.

## Should fix

- **Resume is untested** (`kaggle/topic-a-e2.json:17`, notebook cell 3 line 15). The code path reads right and the
  `**` glob covers either mount layout. Unverified: whether a kernel may attach its own slug as `kernel_sources`.
  Use a new slug per session (`-s2`). An empty or wrong source silently restarts from zero: add an
  `E2_EXPECT_RESUME=1` assert.
- **Accepted `rl,p` outputs stay usable** if `out_dir` (`P1`, no smoke suffix), `batch_size`, cap, dtype and other
  run fields are unchanged, apart from item 4. So a larger batch must be decided now. Smoke outputs go to `P1_smoke`
  and never mix. Pin `transformers` (cell 1 line 4; today only a warning) and record a script hash in `meta.json`.
- **Many files:** `rl,p` writes about 500, downloaded 20 per page. The CLI follows pages, but one failed request
  fails the step and nothing is committed. Have the notebook also zip `out_dir` and download only that for results
  (keep the folder for resume). Unpinned `pip install kaggle` can change this behaviour.
- **Noise-match race** (`:261-302`): if `rl_noise_w3` and `p_noise_w3` land on different workers, both write the same
  `.tmp` file. The `core` split puts both on one worker; a two-noise shard would not.

## Checked

Script bundling, `machine_shape` in metadata, atomic per-batch files, skip of finished batches, round-wise batches,
and no `.gitignore` rule dropping outputs: no problem found by reading.
