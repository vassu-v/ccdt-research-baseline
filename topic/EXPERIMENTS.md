# Experiment plan (topic A)

Date: 2026-12-23. Status: plan only; nothing run. Pre-register this file (commit hash in the run
log) before E1's first real run, and do not change the kill/go thresholds after seeing data;
if a threshold must change, log the change and the reason (QWER, 2612.01177, was criticized for
changing its gate after the first result).

## 0. Competing hypotheses (from FINDINGS.md)

- **H-erase:** low-bit PTQ systematically removes the RL delta and pulls the child toward its
  parent, most at RL-active (fork/disagreement) positions.
- **H-noise:** PTQ keeps the RL delta in expectation (dither argument) but adds noise; any
  parent-like behavior (higher entropy, more hesitation, longer CoT) is what the same amount of
  unbiased noise would do.

They make different predictions on three measurements, each against a matched-noise control:

| Measurement | H-erase predicts | H-noise predicts |
|---|---|---|
| Weight projection retention pi = <Q(W_RL)-W_P, d>/\|\|d\|\|^2 (d = W_RL - W_P) | pi < 1 (e.g. <= 0.8) | pi ≈ 1 |
| Logit-space delta survival S (quantize parent too; see 1.3) | S << 1 | S ≈ 1 (noisy) |
| Logit-space reversion rho (q relative to FP RL and FP parent) | rho > rho_noise | rho ≈ rho_noise ≈ 0 |
| Flip-to-parent share at disagreement positions | > noise control | ≈ noise control |
| Entropy rise at forks | present | present in both (not diagnostic alone) |

## 1. E1: weights + teacher-forced reversion diagnostic (Kaggle/Colab T4)

**Goal:** decide H-erase vs H-noise cheaply, before any generation sweep or method work.

### 1.1 Models
P1 (R1-Distill-Qwen-1.5B -> DeepScaleR-1.5B-Preview) first. Then P4 (Qwen2.5-Math-1.5B ->
Oat-Zero, RL) with C1 (same parent -> R1-Distill, SFT) for the RL-vs-SFT contrast, and P2
(DeepScaleR -> L1-Qwen-1.5B-Exact) for length RL. See `MODELS.md`.

### 1.2 Weight-level part (CPU streaming; no GPU needed; ~10-20 min per pair)
For each of the 196 block linear layers (q,k,v,o,gate,up,down x 28), per group of 128 along the
input dimension:
- d = W_RL - W_P (fp32); step s of the quantizer applied to W_RL.
- |d|/s histogram; fraction of weights with |d| < s/2 ("sub-step").
- Quantizers: RTN asymmetric min-max INT8 (sanity), INT4, INT3, INT2 (g128); MXFP4 (block 32,
  power-of-two scale); NVFP4 (block 16, E4M3-rounded scale). GPTQ is in 1.3 because it needs
  activations.
- Metrics: projection retention pi, cosine retention c = cos(Q(W_RL) - W_P, d), masking rate
  (fraction where Q(W_RL) and Q(W_P) have the same code), sign agreement of
  Q(W_RL) - Q(W_P) with d among changed codes, and the dither check E[Q(w+d) - Q(w) | bin of |d|/s]
  vs d.
- **Controls:** (a) permuted delta: d permuted within each row (same values, sparsity and row norm,
  RL structure destroyed), added to W_P; (b) noise-matched quantizer: W_RL + U(-s/2, s/2) per weight
  (same error variance as RTN, unbiased and independent of everything).
- Stratify every comparison by |d|/s bins so the SFT child (much larger delta) is compared with RL
  children at the same ratio.

### 1.3 Function-level part (T4, fp16 with automatic fp32 fallback)
- **Traces:** N = 64 MATH-500 problems (fixed random subset, seed 0), one trace each from the FP
  RL child, temperature 0.6, top-p 0.95, max 4,096 new tokens (configurable; a cap-hit trace is
  kept but flagged). Unit of analysis = trace (one per problem, so no nesting).
- **Variants teacher-forced on the same tokens:** P, RL; RL and P each under RTN-W4, RTN-W3,
  GPTQ-W4, GPTQ-W3 (g128, 64 x 1,024-token WikiText-2 calibration; a second GPTQ calibration on
  held-out RL traces as the RAC/RECAP-style variant); RL + noise-matched control at W4 and W3
  (3 noise seeds); optional MXFP4/NVFP4 RTN.
- **Storage:** for every position keep the FP RL model's top-256 token ids; for each variant store
  log-probs at those ids plus the tail mass (257 bins, fp16), exact full-vocab entropy and argmax.
- **Per-token quantities** (on the 257-bin distributions, log-probs centered under pi_RL):
  - KL_RP = KL(pi_RL || pi_P): where RL changed behavior.
  - delta survival S_t = <l_qRL - l_qP, l_RL - l_P> / \|\|l_RL - l_P\|\|^2, where q-RL/q-P are the
    quantized child/parent. Shared quantization noise cancels; S = 1 survives, 0 erased.
  - reversion rho_t = <l_q - l_RL, l_P - l_RL> / \|\|l_P - l_RL\|\|^2 (0 = no pull toward parent,
    1 = full reversion).
  - entropy change H(q) - H(RL), compared with H(P) - H(RL).
  - argmax outcome at disagreement positions (argmax_RL != argmax_P): q keeps RL's token / flips to
    the parent's token / flips elsewhere.
  - CONTEXT.md's R = KL(q||RL)/[KL(q||RL)+KL(q||P)] is logged only as a secondary number
    (R > 0.5 = closer to parent; noise alone gives ~0.5).
- **Aggregation:** ratio-of-sums per trace (sum of numerators / sum of denominators), then mean
  over traces with a trace-level bootstrap (10,000 resamples) 95% CI. Buckets: deciles of FP RL
  entropy, deciles of KL_RP, and disagreement positions. Paired differences (variant minus
  noise control) are bootstrapped over traces.
- **Activation-weighted weight retention:** pi_H = <Q - W_P, d>_H / <d, d>_H with H = X^T X from
  RL-trace activations (computed during GPTQ), so weight retention is measured where the inputs
  actually live.

### 1.4 Seeds and sample size
- Deterministic parts (RTN, weight metrics) need no seeds; between-condition comparisons are
  bootstrapped over the 196 matrices.
- GPTQ: 3 calibration-subset seeds for the W3 condition (variance from the calibration draw).
- Noise control: 3 seeds.
- Power (statistical-power skill, paired design, trace as unit): to detect a 0.05 difference in
  rho or S between a quantizer and its noise control, assuming a trace-level SD of the paired
  difference of 0.10 (assumption; replace with the pilot's SD after the first 16 traces),
  dz = 0.5 needs about 34 traces for 80% power at alpha 0.05 two-sided; N = 64 gives about 97%
  power at dz = 0.5 and 80% at dz ≈ 0.36. Raise N to 128 if the pilot SD is above 0.15.

### 1.5 Kill / go rules (pre-registered)
Primary condition: GPTQ-W3 and RTN-W3 on P1 (W4 reported but expected to be mild).
- **GO (H-erase):** S <= 0.8 with the 95% CI excluding 1, AND rho exceeds the noise control by
  >= 0.05 (paired CI excluding 0), AND at disagreement positions the flip-to-parent share among
  flipped tokens exceeds the noise control's by >= 10 percentage points. Replicate on one more
  pair (P4 or P2). Then run E2 and E3.
- **PIVOT (H-noise):** S's CI includes 1 and rho is within +/-0.03 of the noise control. Then the
  paper is "quantization drowns RL rather than undoing it": run E2 with the noise control, and E3
  becomes the SNR variant (FINDINGS.md, "nearest still-open variant").
- **Ambiguous:** anything else; increase N to 128 and add P4 before deciding.
- **Sanity gate (stop and debug):** INT8 RTN must give S >= 0.95 and |rho| <= 0.02; FP RL teacher-
  forced on its own traces must give KL(RL||RL) = 0 exactly; any NaN in fp16 triggers fp32.

### 1.6 Runtime (T4 16 GB, estimates, not measured)
Trace generation 64 x ~3k tokens with HF `generate` (batch 8): 15-30 min. Each teacher-forced
pass over ~200k tokens: 1-3 min. GPTQ for a 1.5B model with 64 x 1,024 calibration tokens:
5-10 min per variant (4 GPTQ variants plus 2 extra seeds; A3 raises this, see below). Weight-level part: 10-20 min on CPU.
**Total ≈ 2-4 h per pair** (amendments add four variants per model), so P1 + P4 + C1 fit in one 9 h Kaggle session if traces are reused.
Disk: ~1 GB of per-token stats per pair.

### 1.7 Amendments made before any real data (2026-12-23)
Checked on a tiny randomly initialised Qwen2 parent/child pair (2 layers, width 128, random sparse delta,
toy tokenizer, 16 traces, CPU). These are pipeline checks, not results about any real model.

- **A1, GO is stricter.** On the toy pair a random-offset RTN quantizer, unbiased by construction, gave
  S = 0.68 [0.61, 0.77], and the noise control gave S = 0.80 [0.78, 0.82]. So S <= 0.8 can happen with no
  erasure: added noise alone can shrink the logit-space delta. GO now also requires the primary's S to be
  below **both** the noise control's and the new dither control's S (paired 95% CI excluding 0). The other
  GO conditions are unchanged.
- **New control `dither_w3`** (3 seeds): Q(w) = s(round(w/s + u) - u), the same u for parent and child. Same
  error variance as RTN, and a weight changes step with probability about |d|/s.
- **Noise control is pooled over its 3 seeds** (per-trace sums averaged), as 1.4 intended. The earlier code
  read seed 0 only.
- **Reported, not a rule:** `damage_matched`, whether the primary and the noise control raise NLL by similar
  amounts (ratio within 2/3 to 1.5). The noise control has RTN's error variance, not GPTQ's.
- **Code brought in line with this plan:** top-256 (was 128), the INT8 sanity gate is now actually run
  (`rtn_w8`), and both primaries (GPTQ-W3, RTN-W3) are read out.
- **Open question for the owner:** the PIVOT rule still asks for S's CI to include 1. By the same toy
  evidence, pure noise may not meet that, which would leave a true H-noise outcome labelled ambiguous. Not
  changed, because loosening a rule needs the owner's decision.

- **A2, exploratory weight-level measure** (added before any real-model data, after opening 2611.38614):
  T = <Q(W_RL) - Q(W_P), d>/||d||^2, the same for the dither control, and T split by |W_P|/s. 2611.38614
  argues that the dither protection fails for updates on near-zero weights, which a grid with an exact zero maps
  to one value. If T for RTN is clearly below T for dither, mostly at small |W_P|/s, that mechanism applies to
  this RL delta. It changes no kill/go rule.

- **A3 runtime (estimate, not measured):** about 19 GPTQ runs and 38 extra forward passes, roughly 4-6 T4-hours
  and about 9 GB of records for P1.
- **GPTQ check (section 4) done on synthetic layers:** against `gptqmodel` 7.15.0 (symmetric off, group 128,
  damp 0.01, act-order and act-group-aware off), four cases (w4, w3, w3 at 1536x1536, w2): reconstruction-error
  ratio 1.0000 in all, at least 99.9% of weights identical. Not checked on the real model's activations.

- **A3, GO and PIVOT are stricter** (2026-12-23, after the code review and design review in `topic/review/`;
  before any function-level result on a real model; the P1 weight-level numbers had been seen and no threshold
  comes from them). Every item only adds a condition. The evidence is algebra and toy pairs, not the 1.5B models.
  - T1 null band. RTN-W3 is compared with `dither_w3` (19 seeds), GPTQ-W3 with GPTQ with subtractive dither
    (`gptqd_w3`, 5 seeds). Band: mean +/- t(0.975, K-1) sd sqrt(1 + 1/K) of the seeds' S. GO needs S below it.
  - T2 damage match. Mean KL(FP parent || quantized parent) of the primary over that of its null must be within
    0.8 to 1.25 (a judgement call); otherwise neither GO nor PIVOT. Rescale the null's dither (`null_scale`) and rerun.
  - T3 positive control. The child with 25% of its update removed (`*_inj`) is scored like the primary. PIVOT
    needs it to fall below the null band.
  - T4. GO also needs S / mean(S_null) <= 0.8.
  - T5. GO needs one primary to meet every condition and the other's S not above its null mean. Replication means
    every condition on P4 or P2 with unchanged settings. A null with mean S < 0.5 is saturated: no verdict. The
    N = 128 run is made once and is final.
  - T6 sanity. A second FP pass of both models gives |S - 1| <= 0.001 and |rho| <= 0.001; fp16 keeps the RL
    delta (cosine >= 0.99). The KL(RL||RL) gate of 1.5 is covered by this.
  - The old noise and dither conditions stay. `gptq_seeds` is (0, 1, 2), as 1.4 says. `top_k` = 0. pi_H uses the
    calibration activations (WikiText), not RL traces as 1.3 says.
  - Correction to section 0: pure noise does not predict S = 1 and rho = 0. It predicts S < 1 and rho > 0
    (S = 1 - rho - parent drift). Read every comparison against the null, not against 1 or 0.
- **A4, PIVOT redefined (loosening L1, adopted by the owner 2026-12-23 11:51 UTC**, before the full run and before
  any E1 smoke-run output had been read). PIVOT (H-noise) now needs, on **both** primaries: S inside the T1 null
  band, damage matched (T2), the null not saturated, and the T3 positive control below the band; the sanity
  gate still applies. It replaces "S's CI includes 1 and rho within +/-0.03 of the noise control", which pure
  noise could not meet. The GO rule is unchanged.
- **A5, run in float32** (2026-12-23, after the 4-trace T4 smoke run, before the full run). The T6 check failed
  in fp16: the fp16 delta has cosine 0.986 with the stored RL delta (bound 0.99). Both models, the quantizers
  and the parent weights now run in float32; the threshold is unchanged. This is the remedy the design review
  named. The smoke run's function-level numbers were seen (4 traces, 256 tokens); no rule is set from them.
- **Proposed loosenings still NOT adopted** (`topic/review/e1-design-review.md`): L2 drop the flip-to-parent
  condition from GO; L3 compare GPTQ-W3 only with the dithered-GPTQ null.
- **Replication pairs** (set before any P4 data): P4 and C1 use max_new_tokens 3584, not 4096, because the models
  have a 4K context. Everything else is unchanged.
- **A6, report-only arm `gptqt_w3`** (added 2026-12-23 while the full run was running, before any of its
  results): GPTQ calibrated on the RL model's own traces for 64 held-out MATH-500 problems, same calibration for
  child and parent. It changes no primary and no rule; it shows how much the GPTQ verdict depends on WikiText
  calibration. Not in the running job; it needs an add-on run (`kaggle/topic-a-e1-gptqt.json`, not queued).
- **A7, replication pair fixed** (2026-12-23, before any function-level P1 number was seen): the replication pair
  for T5 is **P4** only, run once, with its limit stated (its stored update is mostly bfloat16 rounding,
  FINDINGS). No second attempt on another pair counts as the replication. P2 was not chosen: its parent is P1's
  child, so it is not independent, and its child was trained with a length instruction our prompt lacks.
- **Reporting safeguards with the verdict** (no rule changed): PIVOT does not exclude erasure under about 25%;
  a GO is shown beside the generic-rounding comparison; see `review/advisor-2026-12-23-next-runs.md`.

## 2. E2: generation on MATH-500 / AIME (24 GB GPU, vLLM)

**Goal:** does the E1 signal show up in accuracy and length, and is it reversion or noise?

- **Models:** P1, P2, P4, C1; P5 (Olmo-3-7B Think DPO -> Think) as a 7B replicate on 48-80 GB.
- **Variants (core 7):** P, RL, RL-GPTQ-W4, RL-GPTQ-W3, RL-RTN-W3, RL-noise-W3 (damage-matched, E2-A1), P-GPTQ-W3.
  Optional: NVFP4/MXFP4 RTN, W2 GPTQ. Fake-quantized weights are saved as fp16 safetensors and
  served by vLLM as ordinary dense models (accuracy is kernel-independent; speed is not measured).
- **Data:** MATH-500 (all 500), k = 4 samples per problem (k = 8 for the E3 final table);
  AIME 2024 + AIME 2025 (60 problems), k = 16. Same prompt template, temperature 0.6, top-p 0.95,
  max 8,192 new tokens for every variant (16k for one confirmation run on P1 to check that caps do
  not drive the result).
- **Metrics:** accuracy (mean over k), mean and median CoT length, cap-hit rate, hesitation markers
  per 1k tokens ("Wait", "Alternatively", "Hmm"), and the **behavioral reversion index**
  B_m = (m_Q - m_RL) / (m_P - m_RL) for accuracy and length, with a problem-level bootstrap CI.
  Problem-level flip-to-parent: among problems where P and RL differ in mean correctness by >= 0.5,
  the share where Q sides with P. Every number is compared with RL-noise-W3.
- **Statistics (Monte Carlo, statistical-power skill, script `/tmp/topica_power/sim.py`;
  assumptions: logit-normal problem difficulty, per-problem model jitter SD 0.5):** MATH-500 at
  80% accuracy, paired by problem: k = 1 gives a 95% CI half-width of ~4.6 points (power 0.39 for a
  3-point difference); **k = 4 gives ~2.4 points (power 0.89 for 3 points, 0.56 for 2 points)**;
  k = 8 gives ~1.7 points (power 0.82 for 2 points). AIME alone is underpowered: 60 problems at
  30% accuracy with k = 16 gives ~3.9 points half-width (power 0.83 for 5 points, 0.43 for 3).
  So MATH-500 k >= 4 is the primary accuracy endpoint and AIME is secondary.
- **Kill / go:** if RL-GPTQ-W4 loses < 1 point vs RL on MATH-500 (CI within +/-2.4), W4 has nothing
  to fix: move the study to W3/W2 and NVFP4. If B_accuracy for RL-GPTQ-W3 is within the CI of the
  noise control's B, the behavioral effect is noise (H-noise). If B_length for P2 (L1) is > 0.3
  and above the noise control, that supports H-erase for length RL (H3).
- **Runtime:** ~10M generated tokens per variant for MATH-500 k = 4 at ~5k tokens average. On a
  24 GB RTX 4090/A10 with vLLM at an assumed 2.5-4k tokens/s for a 1.5B model, ~45-70 min per
  variant, so the core 7 variants of one pair ≈ 6-8 h (one rented session); on an A100/H100
  roughly 2-3x faster. AIME adds ~1M tokens per variant. These throughputs are assumptions to
  check in the first 10 minutes of the run.

**E2 amendment E2-A1** (2026-12-23 ~18:15 UTC, before any E2 data exists; approved by Shorya). Reason: the noise
control damaged the model less than GPTQ, so GPTQ could look RL-specific only because it hurts more; and the old
"is noise" test ignored the pairing, so too few samples could read as noise.
- **Damage match:** the noise amplitude is scaled until the mean per-token KL(FP parent || noisy parent) equals
  that of GPTQ on the parent within 5%, on traces the FP parent samples for 16 GSM8K test problems (not evaluated;
  the RL child is not used). The same amplitude is applied to the RL child. One noise seed: noise-draw variance is
  not covered (limitation).
- **"Is noise" test:** on the paired difference D = B_GPTQ - B_noise (problem bootstrap, MATH-500 accuracy):
  *specific* if D's 95% CI is above 0; *less than noise* if below 0; *noise (H-noise)* only if the CI includes 0
  and lies within ±0.25; otherwise *inconclusive*, add samples. P2 length: B_length > 0.3 and the CI of D above 0.
- E2 runs `rl,p` first and goes on only if the parent-to-RL accuracy gap excludes 0.

**E2-A2** (2026-12-23 ~18:25 UTC, before any E2 data; from the advisor's review of E2-A1,
`review/advisor-2026-12-23-e2-a1.md`):
- A flat extra GPTQ loss on parent and child would read as reversion. So `p_noise_w3` is added (core 8), and
  *specific* also requires (RL_GPTQ - RL_noise) - (P_GPTQ - P_noise) on accuracy to have its 95% CI below 0.
  The parent starts lower, so its room to lose differs; this is a stated limitation.
- No accuracy verdict is printed while MATH-500 is incomplete.
- Samples are generated one round at a time and k may only be raised. k is chosen after `rl,p` from the observed
  parent-to-RL gap (with a small gap, "noise" is practically unreachable at k = 4: advisor's synthetic estimate).
- GSM8K revision pinned; a cached noise amplitude is refused if its settings differ.
- Kept as limitations: KL over the top 32 tokens plus tail, child damage not recorded, one noise draw.
- **Choosing k** (set 2026-12-23 ~19:00 UTC, before any E2 data): let g be the RL-minus-parent accuracy gap on
  MATH-500 from the `rl,p` shard, and h(k) the planned paired half-width (2.4, 1.7, 1.2 points for k = 4, 8, 16;
  planning estimates from the simulation above). Use the smallest k in {4, 8, 16} with h(k) <= 0.25 g
  (g >= 9.6, 6.8, 4.8 points). If g excludes 0 but is below 4.8 points, a "noise" verdict is not reachable: ask the
  owner before spending GPU time on it.
- **How E2 runs** (supersedes the vLLM/fp16 lines above): `scripts/e2_generate.py`, `transformers`, float32.

## 3. E3: PAQ vs baselines (only after a GO or a PIVOT decision)

- **Models:** P1 (1.5B) and P5 (Olmo-3 7B Think, QuantLRM's own setting) at W3 g128 (main) and W4
  and NVFP4 (secondary).
- **Baselines** (same bit budget, group size, and calibration token budget):
  1. RTN; 2. GPTQ on WikiText-2/C4; 3. GPTQ on self-generated RL traces (RAC/RECAP-style
  calibration); 4. QWER-style weights (per-token KL(FP||quantized), closed loop); 5. QuantLRM
  (delta -> AWQ channel importance; reimplement from the paper if no code; mark as reimplemented);
  6. DAQ ported to INT: per-group scale search maximizing delta cosine; 7. AWQ (llmcompressor or
  autoawq, version recorded); 8. GPTQ with the same rank-r EoRA compensator when PAQ uses one.
- **PAQ variants (ablations):**
  - PAQ-a: GPTQ with Hessian H = sum_t w_t x_t x_t^T, w_t = clip(KL(pi_RL || pi_P)_t, floor) / mean,
    on RL traces (parent-referenced token weights; the only change from baseline 3).
  - PAQ-b: PAQ-a + per-group scale/zero search maximizing the activation-weighted delta survival
    <Q - W_P, d>_H / <d, d>_H subject to a reconstruction-error cap (DAQ-style, but INT, activation-
    weighted, inside GPTQ).
  - PAQ-c (if H-noise): noise shaping, i.e. penalize the component of the output error along the
    RL delta (per-row rank-1 addition to H via Sherman-Morrison; feasibility to check, cost
    O(d_out * d_in) extra per column).
  - Optional rank-16/64 compensator under the same weighted H, reported separately.
- **Metrics:** MATH-500 k = 8 (primary), AIME24+25 k = 16, length and cap-hit, E1's S and rho,
  quantization wall time.
- **Seeds:** 3 calibration seeds for PAQ-b and the two strongest baselines; report mean and 95% CI;
  paired by problem.
- **Win rule:** PAQ beats the best baseline by >= 2 MATH-500 points (paired CI excluding 0) at W3,
  or by >= 3 points on AIME24+25, on at least 2 of the 3 pairs, with no worse length inflation.
  Otherwise publish the E1/E2 diagnostic alone (workshop / TMLR).
- **Runtime:** quantization minutes per variant (1.5B) to ~1 h (7B GPTQ + scale search); evaluation
  dominates: ~8 variants x 1-2 h on a 24-48 GB GPU, i.e. two 8-9 h rented sessions.

## 4. Threats to validity (scientific-critical-thinking)

- **Entropy confound:** handled by the noise-matched control at the same error variance and the
  quantized-parent control (S).
- **Trace selection:** traces come from the FP RL child, so positions are on its distribution; a
  second set from the parent (16 traces) checks that the result does not depend on this.
- **Top-256 truncation:** report the mean tail mass; if it exceeds 1% at high-entropy positions,
  raise K.
- **Simplified GPTQ:** our minimal GPTQ uses sequential quantized-block inputs, no act-order, damp
  0.01; validate against `gptqmodel` (version recorded) on one layer set: per-layer reconstruction
  error within 5%.
- **fp16 on T4:** Qwen2 models can overflow in fp16; the notebook checks for NaN/inf and falls back
  to fp32 (1.5B fits in 16 GB at fp32).
- **Multiple comparisons:** primary endpoints are fixed above (S and rho at W3 on P1; MATH-500
  accuracy for E2/E3); everything else is reported as exploratory.
- **Checkpoint drift:** pin Hub revisions (see MODELS.md).
