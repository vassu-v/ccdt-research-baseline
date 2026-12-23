# E1 code review (before any Kaggle run)

Date: 2026-12-23. Reviewed at HEAD 7cc08fa (E1 script, notebook and plan unchanged since 9424c92; commit
d6250ad, made during the review, does not change them).
Line numbers refer to `scripts/e1_reversion.py` unless another file is named.

## Verdict

The pipeline runs on transformers 4.51 and 5.27 and should fit a T4. Fix findings 1-3 before the first
function-level run; they change the primary numbers or how they are judged. No function-level run of the
primaries exists yet, so this can still be a pre-data amendment. The weight-level run on real P1 has
finished, so any change to weight metrics (findings 4 and 4b) is now post-data and should be logged as such.

| # | Severity | Finding |
|---|---|---|
| 1 | High | Three GPTQ seeds silently replace the primary with seeds 1 and 2 only |
| 2 | High | CIs ignore quantizer-noise variance, so single decision conditions pass on pure noise |
| 3 | High | Code pools tokens; the plan specifies per-trace ratios |
| 4 | Medium | Masking rate and sign agreement compare raw codes (wrong in the finished results) |
| 4b | Medium | The finished run's MXFP4 retention of 1.59 is a bf16 artifact |
| 5 | Medium | A resumed Kaggle run imports the old script |
| 6 | Medium | `pi_H` is weighted by WikiText activations, not RL traces |
| 7 | Low-medium | fp32 fallback happens only at model load |
| 8 | Low-medium | Planned checks with no code |
| 9-12 | Low | top_k, prompt template, bin aggregation, small items |

## 1. Three GPTQ seeds overwrite the primary

- **Where:** 1075 (names), 927-939 (`pool_seeds`), 1169-1172 (overwrite).
- **Scenario:** plan 1.4 requires 3 calibration seeds, and notebook line 61 suggests `(0, 1, 2)`. The records
  are named `gptq_w3`, `gptq_w3_s1`, `gptq_w3_s2`. Pooling matches only `_s<n>`, so `summ["gptq_w3"]`
  becomes the mean of seeds 1 and 2 (same for `gptq_w4`). Seed 0 is dropped and the readout uses the result.
- **Verified:** toy run. Per-seed S = 1.20, 1.34, 0.29. The reported `gptq_w3` S = 0.816, which is the mean of
  the last two (all three: 0.946).
- **Also:** the default is one seed, so plan 1.4 is not met, and `check_resume` (325) refuses to add seeds later.
- **Fix:** suffix every GPTQ seed including 0, as for noise; let seeds be added on resume; run 3 seeds for W3.

## 2. CIs cover trace sampling only

- **Where:** 836-852, 942-953, 965-994; `topic/EXPERIMENTS.md` 1.7, A1.
- **Scenario:** RTN and GPTQ primaries are one realization of rounding, and the controls average 3 seeds. The
  bootstrap resamples traces only, so an offset shared by every trace looks significant.
- **Verified on the toy pair only** (40 noise and 40 dither seeds, 64 traces). A noise seed used as a fake
  primary, unbiased by construction, was compared with 3 other noise seeds. The paired 95% CI excluded 0 in
  **78% (S) and 79% (rho)** of 400 draws (nominal 5%). rho's SD across seeds was 0.55 against a CI half-width
  of 0.15. The full GO rule fired in 0 of 400 draws because the flip condition blocked it.
  **Not verified on the 1.5B model**, where seed variance should be smaller but is unmeasured.
- **Related:** for one model, the dither error and the noise error are both U(-s/2, s/2) independent of the
  weight. So the dither child and the noise child have the same distribution: the same null for rho and the
  same expected S. Only the parent-child coupling differs, which adds variance. Over 40 seeds, S (mean +/-
  standard error) was 0.756 +/- 0.047 (dither) and 0.819 +/- 0.006 (noise). A1's 0.68 against 0.80 is not
  evidence of a different null.
- **Fix:** amend before the run. Use 8-10 control seeds, report S and rho per seed, and require the primary
  to fall outside the control seeds' spread (or bootstrap seeds and traces together). Do not count dither as
  an independent second hurdle. Each extra seed of one control costs about 2 T4-minutes.

## 3. Estimator differs from the plan

- **Where:** 836-843, 909-924; plan 1.3 "Aggregation" (lines 74-77).
- **Scenario:** the plan takes a ratio per trace, then the mean over traces. The code takes
  `sum(num) / sum(den)` over all traces, so long and capped traces dominate. Arithmetic illustration, not a
  measurement: a quarter of traces at 4,096 tokens with S = 0.7 and the rest at 800 tokens with S = 0.9 give
  0.77 pooled (passes the 0.8 cut) and 0.85 by the plan.
- **Verified:** by reading. On equal-length toy traces the two nearly agree (0.252 against 0.247); the gap on
  real traces is not verified.
- **Fix:** bootstrap the mean of per-trace ratios (handle traces with `den = 0` in the disagreement bucket), or
  amend the plan now.

## 4. Masking uses raw integer codes

- **Where:** 353 (`mask_rate`), 356-358 (`sign_agree_changed`), 386 (`perm_mask_rate`).
- **Scenario:** parent and child get their own zero points. `-wmin/s` sits near a half-integer, so a tiny
  delta flips the zero point and all 128 codes shift by one while the values hardly move. They count as
  "changed", with a sign unrelated to the delta.
- **Verified on 9 real P1 matrices** (layers 0, 13, 27), raw code against grid level (`code - zero`):

| | changed, raw / level | sign agreement, raw / level |
|---|---|---|
| INT3 | 0.61% / 0.15% | 0.50 / 0.96 |
| INT4 | 0.88% / 0.32% | 0.62 / 0.96 |
| INT8 | 8.6% / 5.1% | 0.78 / 0.98 |

  The finished rows carry it: numel-weighted `sign_agree_changed` = 0.503 (INT3), 0.625 (INT4), 0.780 (INT8).
  Read as is, this says flips are random in sign. It is not a kill/go input, and the section d6250ad added to
  `topic/FINDINGS.md` quotes neither number.
- **Fix:** return the zero point from `rtn_int`, compare `code - zero`, and recompute the weight-level rows.

## 4b. MXFP4 "retention 1.59" is a dtype artifact

- **Where:** `topic/FINDINGS.md`, weight-level table ("cause not checked"); 203-211 (`mxfp4`).
- **Scenario:** the parent is stored bf16 and MXFP4 block scales are powers of two, so parent values and grid
  midpoints share one lattice. Parent weights that sit exactly on a midpoint flip by a whole step half the
  time, however small the delta (85% of deltas are under one bf16 spacing).
- **Verified on the same 9 matrices:** pi = 1.59, as in the full run. 1.2% of parent weights are exact ties
  and supply 82% of the numerator (pi = 0.30 without them). Breaking ties by 1e-5 jitter leaves 1.60, so the
  tie rule is not the cause. Spreading each parent value uniformly within its own bf16 spacing, delta
  unchanged, gives **pi = 0.97** (NVFP4 0.99, INT4 1.00).
- **Fix:** do not read the MXFP4 row as retention; label it a lattice effect and add a de-latticed row. An
  MXFP4 function-level comparison on this pair would carry the same confound (none is in the notebook config).
  The comment on line 173 is also wrong: `bucketize` sends ties to the lower value.

## 5. Resume imports the stale script

- **Where:** notebook lines 89-90 (cell 3); `scripts/kaggle_bundle.py:44` and `:69`.
- **Scenario:** the bundle writes `e1_reversion.py` into `/kaggle/working`, so it is part of every run's
  output. Fix a bug, attach that output to resume (`kernel_sources` now allows it), and cell 3 picks
  `/kaggle/input/**/e1_reversion.py` first: the old code runs.
- **Verified:** ran cell 3's source with the paths redirected to a scratch tree; it imported the stale copy.
- **Fix:** put `./e1_reversion.py` first. Store a script hash in `config.json` and refuse to reuse records
  made by different code. Trace generation is also saved only after all batches; checkpoint it per batch.

## 6. `pi_H` uses the wrong activations

- **Where:** 1122-1124, 714-721; plan lines 78-80.
- **Scenario:** `H` comes from the calibration set, which is WikiText by default. The plan defines `pi_H` with
  RL-trace activations, so the report would mislabel it.
- **Verified:** by reading.
- **Fix:** accumulate a second `H` from the traces, or rename it and amend the plan.

## 7. fp32 fallback only at load

- **Where:** 473-480 (probe), 759-761 (raises), 545-548 (generation, no handling); plan lines 103-104 says any
  NaN triggers fp32.
- **Scenario:** overflow during generation or in a quantized variant aborts the run instead of falling back.
  After a load-time fallback, a resumed session whose child records are complete can load the parent in fp16
  (1095-1102), mixing dtypes.
- **Verified:** by reading. Likelihood looks low: peak activation on the real child in fp16 was 3,870 (limit
  65,504) on two short prompts, on CPU. Quantized variants and GPU behaviour not verified.
- **Fix:** reload in fp32 and redo that model's records; save the resolved dtype.

## 8. In the plan, not in the code

Verified by search and reading:

- `KL(RL||RL) = 0` determinism gate (plan 1.5).
- 16 parent-generated traces (plan 4).
- Mean tail-mass report (plan 4). On the real FP models I measured 9e-7 (child) and 2e-5 (parent), max 0.001,
  so K = 256 is fine there; quantized variants not checked.
- Second GPTQ calibration on held-out RL traces as a variant (plan 1.3). Only a global switch exists, and
  nothing produces held-out traces.

## Low

9. **top_k = 50 is applied silently** (545-548). The plan lists only T = 0.6 and top-p 0.95. Verified on
   5.27 by recording the warpers `generate` builds. Pass `top_k=0` or write it into the plan.
10. **Prompt templates differ.** The parent's template appends `<think>\n`; the child's does not. Prompts use
    the child's, so the parent is teacher-forced off its own template. Verified with both real tokenizers;
    the real child emits `<think>` itself first. Note it in the paper, or check the first positions.
11. **Bin summaries are not pooled ratios** (445-450): `Tw0_*` and `transmit_*` weight each matrix by its total
    delta energy, not the energy in the bin. Synthetic case: 0.164 reported, 0.042 pooled. On the real P1 rows
    `Tw0_*` agrees to 3 decimals, so there is no current effect.
12. **Small items.** CLI default variants (59) lack `rtn_w8` and `dither_w3`, so it reports STOP and can never
    report GO. The flip condition is skipped silently if `toP_share_of_flips` is missing (980-984). GPTQ is block-sequential but
    not true-sequential (`gptqmodel` defaults to true-sequential), so `down_proj` sees unquantized
    `gate`/`up`. Empty bins are written as `NaN`, which is not strict JSON.

## Checked and found sound

- The repo toy test, including the known answers for S and rho, passes on transformers 4.51.3 and 5.27.1.
- Both real tokenizers encode test strings exactly as `tokenizer.json` does, on both versions.
- `generate` still uses the KV cache although `model.config.use_cache = False`.
- **INT8 sanity gate on the real pair passes:** S = 1.005 [0.999, 1.013], rho = -0.004 [-0.012, 0.002]
  (CPU, fp16, 4 traces x 160 tokens). No W3, W4 or GPTQ function-level numbers were computed on real data.
- Unbiased controls on real weights: `dither_T` 0.998-1.000, `noise_pi` 0.988-1.006.
- Note for the write-up: rounding the fp32 child to fp16 moves it by 17% of the RL delta norm
  (`||delta|| / ||W_P||` = 0.12%). The function-level "RL" model is the fp16 child.

## T4 runtime and memory, full notebook config (estimates, not measured on a GPU)

**GPU memory** (fp16; fp32 fallback in brackets). Weights: 1.777e9 parameters = 3.55 GB [7.1].

- Generation, batch 8: KV cache = 28 layers x 2 x 2 heads x 128 x 2 B = 28.7 KB per token, x 8 x 4,300 =
  1.0 GB (about 2 GB while it grows). Peak about 5.5 GB [11].
- Teacher forcing: a 512 x 151,936 chunk is 0.16 GB fp16 plus four 0.31 GB fp32 temporaries. About 5.5 GB [9.5].
- GPTQ: `down_proj` Hessian 8,960^2 x 4 B = 0.32 GB plus about four working copies, and 0.2 GB of calibration
  inputs. About 6 GB [9.5].

No out-of-memory expected. Host RAM stays under 8 GB (two 2.6 GB weight copies plus records).

**Disk.** Model cache 10.7 GB. One record: 526 B x 192,000 positions (64 traces x about 3,000) = 101 MB.
30 records = 3.0 GB, plus top-k ids stored twice (0.4 GB): about 3.5 GB of the 20 GB `/kaggle/working` limit.
The plan says about 1 GB.

**Time.**

| Step | Arithmetic | Minutes |
|---|---|---|
| Download and load | 10.7 GB | 3-5 |
| Weight level | 2.4e10 CPU random floats at 145 M/s (this container's CPU) = 2.7 min, plus GPU work | 5-10 |
| Traces | 8 batches x up to 4,096 steps x 20-40 ms | 11-22 |
| Teacher forcing | 3.35 GFLOP/token x 192k = 0.64 PFLOP per pass at 20-40 TFLOP/s, plus overhead; 30 passes | 15-30 |
| GPTQ, 4 runs | per run: 0.35 PFLOP fp32 Hessians at 6 TFLOP/s (1 min), 509k column steps (0.5-1 min), forwards | 8-12 |
| Metrics | | 1-3 |
| **Total** | | **about 45-80** |

This is inside the plan's 2-4 h and the 12 h session limit. Three GPTQ seeds add about 25 minutes.

## Reproduction

Scripts are in `/tmp/claude-0/s/158230519756/scratchpad/review_code/` (temporary): `toy_gptqseeds.py` (1),
`toy_seeds.py` then `toy_null.py` (2), `toy_estimator.py` (3), `real_mask.py` (4), `tie_check.py` (4b),
`resume_glob.py` (5),
`agg_check3.py` (11), `real_int8.py`, `real_child.py`, `tokcheck.py`, `topk_check.py`, `cache_check.py`.
The real-model checks read weights another job had already cached; nothing was downloaded for them.
