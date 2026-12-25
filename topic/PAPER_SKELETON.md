# Paper skeleton (topic A)

Status 2026-12-25: draft skeleton. The full E1 output-level run on P1 is done; the joint verdict is **AMBIGUOUS**.
No E2 or E3 result exists. Text in `[[...]]` is a placeholder; fill it only from our own full-run outputs (not smoke or
toy runs), with seeds and intervals. `EXPERIMENTS.md` 1.5 with A1-A7 decides the E1 outcome (section 6); E2 follows
section 2 with E2-A1 and E2-A2. E1 numbers: `results/qr-topic-a-e1-reversion/results/e1/P1_r1distill_to_deepscaler/`.

## Working title
*How Much of an RL Update Survives Low-Bit Quantization?* ("Survives" means the share S of 3.4, not behaviour.)

## Abstract
RL fine-tuning changes the weights of a reasoning model by amounts that can be far smaller than a low-bit quantization
step. We ask whether 3-bit post-training quantization removes that change and moves the model back toward its pre-RL
parent, or only adds noise (4-bit is reported descriptively). On the same reasoning traces we compare the RL model and
its parent, each quantized the same way, against unbiased null quantizers and a positive control with part of the update
removed. We measure how much of the RL-vs-parent difference in next-token distributions is kept (S), the pull toward
the parent (rho) and argmax flips where the two models disagree. On one pair of 1.5B models and 64 traces sampled from
the RL model, S at 3 bits was 0.708 [0.692, 0.724] for round-to-nearest (RTN; null band [0.537, 0.764], 19 seeds) and
0.684 [0.660, 0.707] for GPTQ (null band [0.447, 0.920], 5 seeds). rho was 0.139 [0.106, 0.171] and 0.190
[0.159, 0.218], against 0.168 [0.136, 0.198] for weight noise. Our pre-registered test did not separate erasure from
noise: RTN alone reads as noise, but the GPTQ test could not be decided, because its null band was too wide to detect
removal of 25% of the weight update. At 4 bits, descriptively, 92-95% of the difference was kept by RTN and GPTQ. These
are next-token distributions, not accuracy. [[If E2 is run: generation accuracy against damage-matched noise.]]

## 1. Introduction (outline)
1. RL fine-tuning is used to build reasoning models, and quantization is used to deploy them.
2. Reason for concern: RL updates are reported to be small and to sit on low-magnitude weights (2505.11711, 2507.17107,
   2511.08567); low-bit quantization is reported to bring back unlearned knowledge (2410.16454).
3. Reason for doubt: unbiased rounding keeps a small update in expectation (dither; lemma stated in 2611.38614).
4. So "the quantized model got worse" or "looks more like the parent" does not show reversion. Noise alone can raise
   entropy (2510.11696) and can shrink the measured output difference. The direction of noise effects on entropy is not
   settled: 2612.33476 reports MXFP4 RTN lowering entropy at high-entropy forks.
5. Question: relative to an unbiased quantizer doing the same damage, is the RL update lost more?
6. Contributions (keep only those the results support):
   - An output-space measurement for RL-tuned reasoning models with the parent quantized the same way.
   - Comparison with unbiased null bands, a damage-match check and an injected-erasure positive control (the control
     was detected for RTN-W3, not for GPTQ-W3).
   - [[If E2 is run: generation accuracy read against damage-matched noise on both the RL model and its parent.]]
   - Flip-to-parent counts at RL-vs-parent disagreement positions.
   - No function-level RL vs SFT claim: P4 and C1 have not been run at output level.
7. Result in one paragraph: the joint verdict is ambiguous. RTN-W3 meets every PIVOT (noise) condition; GPTQ-W3 cannot
   be decided. Neither primary meets the GO (erasure) rule. This is one pair, and not a finding that nothing is lost.

Wording rule: say "we found no paper doing this in a logged search", never "no prior work exists".

## 2. Related work
Read depth varies (full, partial, abstract only; see `survey/`). Re-read each cited claim before submission.

**Quantization of reasoning models.** Prior work benchmarks low-bit reasoning models and reports damage that depends on
bit width and model size, often with longer outputs (2504.04823, 2505.11574, 2606.25519, 2612.11997). Damage is reported
to concentrate on hesitation or branch positions (2606.00206), and calibration data affects output length (2612.01177,
v2). These studies take the quantized model's own full-precision version as reference. We add the pre-RL parent as a
second reference.

**RL, then quantization.** 2511.15694 applies GRPO and then quantizes, and reports that part of the reward gain is lost;
we found no quantized parent or weight-change analysis in what we read. 2509.18382 quantizes a length-control RL model.
2504.04823 already compares quantization loss for an RL model and a distilled model said to share a base (accuracy
only), so an RL-vs-SFT contrast is not wholly new. 2601.14888 studies quantization-aware training for reasoning models.

**Does quantization undo fine-tuning?** This question and design have precedents, and we do not claim them. 2608.06564
tests whether 3-bit quantization partly undoes instruction tuning, using matched base builds and first-token margins,
and rejects this as a general account. 2603.22324 reads a drop in one style score after FP8 quantization as movement
toward the base model. 2612.06673 quantizes both original and edited models (abliteration) and reads the interaction
against noise floors. 2611.00665 quantizes the base and a fine-tuned model, uses a size-matched noise control, reports
that the weight-level update is almost entirely kept in direction while behavior still shifts. For unlearning,
2410.16454, 2605.15138, 2602.13151 and 2605.02196 study small updates lost under quantization. 2605.15208 reports bias
appearing at low bits without testing a base model. We differ by studying RL-tuned reasoning models, measuring per token
along long traces, and comparing with null bands.

**Why small updates may survive or vanish.** The dither argument is not ours: 2611.38614 states it as a lemma and
credits Schuchman (1964; not opened) and Gray and Stockham (1993; not opened). Its lemma assumes |update| below the step
and a rounding phase that is uniform and independent of the update, which it calls a heuristic modelling assumption. It
also shows a failure case: updates concentrated on near-zero weights can fall into one quantization cell (their setting
is unlearning). Merging a small update into an already low-precision release loses much of it (2611.32064, 2609.04526);
our releases are not on the quantization grid. 2611.22186 finds that shuffled or Gaussian copies of a quantization error
do not reproduce the real error's effect, which limits what any unbiased null can show.

**What RL changes.** Besides the sparsity results above, RL solutions are reported to stay close to the base in KL
(2509.04259), RL is reported to act mainly on high-entropy fork tokens (2506.01939), and much of the gain to sit in the
few tokens where RL and base disagree (2610.24663). Random weight changes of the same size also change outputs mostly
where the base is uncertain (2612.00364), which is why we need matched nulls.

**Quantizers that use the fine-tuning change.** QuantLRM (2602.02581) turns fine-tuning updates into channel importance
inside AWQ-style scaling. DAQ (2603.22324) searches FP8 scales that preserve the update. AAQ (2511.07842) uses a
parent-contrastive loss for safety. Token-weighted GPTQ Hessians exist (2503.01820, 2612.01177, 2609.17890 for pruning).
In 2612.01177 the KL weighting was the method of v1; v2 keeps it only as an exploratory control (W3-cl) inside a study
of calibration data. We propose no method unless E1 shows erasure.

Standard baselines, both read in part: GPTQ (2210.17323, v2) and AWQ (2306.00978, v6). Our E1 GPTQ is a minimal
implementation calibrated on WikiText-2, not either paper's setup.

**Not opened, could matter.** A blog post with an informal flip-to-parent count, and Kim, Jo and Kim, "Quantization does
not undo abliteration" (ARTMAN at ACSAC 2026, listed as to appear), known only second-hand through 2612.06673 as finding
that no quantizer restored refusal. Do not cite either as read; open both first.

## 3. Method
### 3.1 Models
| ID | Parent | Child | Role |
|---|---|---|---|
| P1 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `agentica-org/DeepScaleR-1.5B-Preview` (RL) | main pair |
| P4 | `Qwen/Qwen2.5-Math-1.5B` | `sail/Qwen2.5-Math-1.5B-Oat-Zero` (RL) | the only replication pair (A7), run once |
| C1 | `Qwen/Qwen2.5-Math-1.5B` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (SFT) | contrast, not a replication |

**P4 stored-precision limit.** Both P4 models are stored in bfloat16. 73% of the entries of its stored update are
exactly zero (9% where |parent weight| < 0.004, 98% where it is >= 0.03), and 64% of the nonzero ones are exactly one
bfloat16 step. The released update is therefore mostly shaped by bfloat16 rounding, not only by training. P4 tests the
released model; a failed replication on it would be hard to interpret. P2 (length RL) is not a replication: its parent
is P1's child. Report the pinned revisions of each run.

### 3.2 E1 hypotheses
- H-erase: low-bit PTQ removes the RL update more than an unbiased quantizer does, pulling toward the parent.
- H-noise: the update is kept in expectation and only noise is added. Noise alone predicts S < 1 and rho > 0, so every
  quantity is read against a null, never against 1 or 0.

### 3.3 Weight level (a check, not a contribution)
196 block linear matrices, group size 128. INT8/4/3/2 RTN, MXFP4, NVFP4. With d = W_RL - W_P:
- **pi** = <Q(W_RL) - W_P, d> / ||d||^2 (pre-registered; reference is the unquantized parent).
- **T** = <Q(W_RL) - Q(W_P), d> / ||d||^2 (exploratory, A2; reference is the quantized parent), also for a dithered
  quantizer and split by |W_P| / step.
- Controls: d permuted within rows; uniform noise of RTN's error variance.

### 3.4 E1 output level
64 MATH-500 problems, one trace each from the full-precision RL child (its chat template, T 0.6, top-p 0.95, top-k off,
up to 4,096 tokens; 3,584 for P4 and C1). All variants are teacher-forced on these tokens, in float32 (A5).
In the P1 run, 17 of the 64 traces hit the 4,096-token cap; there are 163,001 positions, 11,164 of them disagreements.
Distributions are stored on the RL child's top-256 tokens plus a tail bin.

With c = log-probs centred under the RL child's distribution and qR, qP the quantized child and parent:
- S = <c_qR - c_qP, c_R - c_P> / ||c_R - c_P||^2 (1 = difference kept).
- rho = <c_qR - c_R, c_P - c_R> / ||c_P - c_R||^2 (0 = no pull toward the parent).
- Flip-to-parent share: among disagreement positions (RL and parent argmax differ) where quantization changed the
  argmax, the share that moved to the parent's token.
- Also: entropy change; secondary index R = KL(q||RL) / (KL(q||RL) + KL(q||P)).

Ratio of sums per trace, then mean over traces; 95% trace bootstrap (10,000). Buckets: entropy deciles, KL(RL||P)
deciles, disagreement positions.

### 3.5 E1 variants and controls
| Variant | Seeds | Role |
|---|---|---|
| RTN-W3 | deterministic | primary |
| GPTQ-W3 (WikiText-2, 64 x 1,024 tokens) | 3 calibration draws | primary |
| RTN-W4, GPTQ-W4 | as above | secondary (no null band, so no verdict) |
| noise-W3, noise-W4 (RTN's error variance) | 3 | noise control |
| dithered RTN-W3 | 19 | null band for RTN-W3 |
| dithered GPTQ-W3 (calibration draw 0) | 5 | null band for GPTQ-W3 |
| RTN-W3, GPTQ-W3 on child with 25% of update removed | as primary | positive control |
| RTN-W8; second full-precision pass | - | sanity |
| GPTQ-W3 calibrated on held-out RL traces (A6) | not run | report only, no null of its own |

Noise and dithered RTN give the same error distribution for one model; passing both is not two independent tests.

### 3.6 E1 decision rules (fixed before any function-level result of the full run)
- **Sanity gate (otherwise stop):** INT8 S >= 0.95 and |rho| <= 0.02; second pass |S - 1| and |rho| <= 0.001;
  run-precision update has cosine >= 0.99 with the stored update.
- **GO, per primary, all of:** S <= 0.8 with CI excluding 1; rho minus noise-W3 >= 0.05 (paired CI excluding 0); S below
  noise-W3 and dithered RTN-W3 (paired); flip-to-parent share minus noise-W3 >= 10 points; S below the null band; S /
  mean null S <= 0.8; parent KL ratio primary/null within 0.8-1.25 (damage match); mean null S >= 0.5.
- **GO overall:** one primary meets all and the other's S is not above its null mean; then every condition again on P4
  with unchanged settings.
- **PIVOT, on both primaries:** S inside the null band, damage matched, null not saturated, positive control below the
  band.
- **Ambiguous:** anything else. N goes to 128 (run once, final) and P4 is added.
- Null band: mean +/- t(0.975, K-1) * sd * sqrt(1 + 1/K) over the K null seeds' S. An unmatched pair may be rerun with a
  rescaled null.

### 3.7 E2: generation (planned; no E2 data exists)
Full plan: `EXPERIMENTS.md` section 2 with E2-A1 and E2-A2; restate it here from there when E2 is run.
- MATH-500 (primary) and AIME 2024/2025; RL and P first, then GPTQ-W3, RTN-W3, GPTQ-W4 and damage-matched noise.
- Verdict on D = B_GPTQ - B_noise (MATH-500 accuracy): specific / less than noise / noise / inconclusive, where
  "specific" also needs the RL-minus-parent interaction below 0.
- `[[E2 variants, k, noise amplitude and verdict: not run]]`

### 3.8 Amendment history (details in an appendix)
A1-A3 tightened E1's rules and A4 loosened PIVOT (owner's decision), all before the full run. A5 moved to float32 after
a smoke run failed a sanity check (it sets no rule). A6 added a report-only arm; A7 fixed P4 as replication. Two further
loosenings were not adopted. E2-A1 and E2-A2 predate any E2 data.

### 3.9 Deviations from the plan (keep this list current)
pi_H uses calibration (WikiText) activations, not RL traces. GPTQ is our own minimal implementation (matched against
`gptqmodel` on synthetic layers only). The 16 parent-generated traces are not implemented. The trace-calibrated arm is
an add-on run. MXFP4 and NVFP4 are weight-level only in E1. The E2 plan text names vLLM and fp16; the harness generates
with `transformers` in float32. E1 on P1: torch 2.11.0+cu130, transformers 5.20.2, Tesla T4, code a75b2a4e4b39.
The ambiguous rule's follow-up (N = 128, add P4) has not been run.

## 4. Experiments
### 4.1 Weight level: P1 (RL), P4 (RL), C1 (SFT), measured
CPU, one run per pair, descriptive only: no rule rests on it. Source: `results/e1-weights-local/`. Intervals are 95%
bootstrap over the 196 matrices; they cover neither pair-to-pair variation nor noise draws.

**Table 1a. pi (against the unquantized parent) and T (against the quantized parent, exploratory).**

| Quantizer | P1 pi | P1 T | P4 pi | P4 T | C1 pi | C1 T |
|---|---|---|---|---|---|---|
| INT8 | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT4 | 1.011 [1.007, 1.016] | 1.012 [1.011, 1.013] | 1.014 [1.009, 1.019] | 0.992 [0.991, 0.994] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT3 | 1.023 [1.010, 1.035] | 1.022 [1.020, 1.023] | 1.025 [1.011, 1.038] | 1.011 [1.005, 1.017] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT2 | 1.009 [0.949, 1.056] | 1.025 [1.020, 1.030] | 1.047 [1.009, 1.082] | **0.655** [0.634, 0.676] | 0.996 [0.993, 1.000] | 0.980 [0.978, 0.981] |
| NVFP4 | 1.006 [0.992, 1.019] | 1.000 [0.988, 1.013] | 0.998 [0.994, 1.002] | 0.989 [0.986, 0.992] | 0.998 [0.997, 1.000] | 0.995 [0.995, 0.995] |

**Table 1b. pi minus the control's pi.**

| Quantizer | P1 minus permuted | P1 minus noise | P4 minus permuted | C1 minus permuted |
|---|---|---|---|---|
| INT4 | -0.003 [-0.009, +0.004] | +0.009 [+0.003, +0.016] | +0.010 [+0.003, +0.017] | -0.000 [-0.000, +0.000] |
| INT3 | -0.003 [-0.018, +0.012] | +0.017 [-0.002, +0.034] | +0.019 [-0.001, +0.038] | +0.000 [+0.000, +0.001] |
| INT2 | -0.019 [-0.079, +0.030] | +0.021 [-0.053, +0.078] | +0.094 [+0.052, +0.134] | +0.018 [+0.014, +0.022] |

What the text may say:
- The pre-registered weight prediction for erasure (pi clearly below 1, e.g. <= 0.8) is not seen on any of the three
  pairs, at any INT width or NVFP4.
- This does not extend to every measure: under T, P4 at 2 bits keeps about two thirds.
- **It does not show that behavior survives.** For P1 and P4 the cosine between Q(W_RL) - W_P and d is about 0.01 at
  INT4: the kept part is a very small piece of a much larger quantized difference. (C1: about 0.87.)
- A pooled value near 1 hides cancellation. On P1 and P4, weights with |W_P|/step < 0.25 have T = 0 at INT4, INT3 and
  INT2 (7-10% of the update's energy at INT4, 36% and 50% at INT2), while the next bin (0.25-0.5) is above 1 at INT4 and
  INT3 (about 1.7-2.0).
- pi near 1 is what dithering predicts when |d| is far below the step (dithered T is 0.998-1.003), so this was a weak
  test of erasure.
- The pairs are different regimes. Median relative weight change: 0.12% (P1), 0.11% (P4), 17% (C1). C1 is not a third
  replication, and RL versus SFT is not a fair contrast without matching on |d|/step.
- P1: few weights change grid level (0.3% at INT4, 5% at INT8); 96% and 98% of those move in the direction of d.

MXFP4 is left out of the tables. On P1 its pi (1.59) is a storage artifact (bf16 parent values on rounding midpoints).
On P4 the permuted-delta pi is 1.25 against 1.00 for the real delta, not checked for the same artifact. C1 gives pi
0.992 and T 0.977.

### 4.2 Output level: P1 only
Sanity gate passed: INT8 S 0.999, rho -0.0002; second full-precision pass S 1.000, rho 0.000; delta cosine 1.0.
Brackets are 95% trace bootstraps; they do not include the quantizer's random draw (that is what the null bands cover).

**Table 2 (main).**

| Variant | S [CI] | rho [CI] | parent KL | S / null mean | null band (K) | parent KL, primary/null | injected S (/ primary) |
|---|---|---|---|---|---|---|---|
| RTN-W3 | 0.708 [0.692, 0.724] | 0.139 [0.106, 0.171] | 0.118 | 1.09 | [0.537, 0.764] (19) | 0.88 | 0.493 (0.70), below band |
| GPTQ-W3, mean of 3 draws | 0.684 [0.660, 0.707] | 0.190 [0.159, 0.218] | 0.120 | 1.00 | [0.447, 0.920] (5) | 0.92 | 0.467 (0.68), **not** below |
| RTN-W4 | 0.951 [0.941, 0.960] | -0.006 [-0.019, 0.007] | 0.020 | none | none | none | none |
| GPTQ-W4, mean of 3 draws | 0.926 [0.918, 0.935] | 0.041 [0.030, 0.052] | 0.022 | none | none | none | none |

- Other GPTQ calibration draws: W3 S 0.749 and 0.652; W4 S 0.933 and 0.924.
- Weight noise, pooled over 3 seeds: W3 S 0.665 [0.646, 0.684] (seeds 0.634, 0.634, 0.729), rho 0.168, parent KL 0.131;
  W4 S 0.943 [0.936, 0.949] (seeds 0.918-0.978).
- Dithered RTN-W3, 19 seeds: S mean 0.650, sd 0.053, range 0.515-0.750; pooled rho 0.210; parent KL 0.125-0.146.
- Dithered GPTQ-W3, 5 seeds: S 0.713, 0.690, 0.790, 0.643, 0.582 (mean 0.683); pooled rho 0.183.
- The 4-bit rows are descriptive only: no null band, so no verdict, and no dithered run at 4 bits.

**Table 3: disagreement positions** (RL and parent argmax differ).

| Variant | keeps RL token | of the changed, share moving to the parent's token |
|---|---|---|
| RTN-W3 | 0.547 [0.533, 0.561] | 0.500 [0.481, 0.519] |
| GPTQ-W3, mean of 3 draws | 0.518 [0.509, 0.528] | 0.544 [0.531, 0.558] |
| weight noise W3 | 0.518 [0.508, 0.528] | 0.513 [0.499, 0.527] |
| dithered RTN-W3 | 0.499 [0.491, 0.506] | 0.521 [0.510, 0.532] |
| dithered GPTQ-W3 | 0.506 [0.497, 0.516] | 0.531 [0.519, 0.543] |
| RTN-W4 | 0.704 [0.692, 0.716] | 0.685 [0.666, 0.705] |
| GPTQ-W4, mean of 3 draws | 0.695 [0.686, 0.704] | 0.687 [0.671, 0.703] |

**Table 4: decision conditions.** Differences are primary minus control.

| Condition | RTN-W3 | GPTQ-W3 |
|---|---|---|
| GO: S <= 0.8, CI excluding 1 | pass | pass |
| GO: rho minus weight noise >= 0.05 | fail: -0.029 [-0.048, -0.010] | fail: +0.022 [0.005, 0.038] |
| GO: S below weight noise (paired) | fail: +0.042 [0.030, 0.054] | fail: +0.018 [0.004, 0.032] |
| GO: S below dithered RTN-W3 (paired) | fail: +0.057 [0.048, 0.066] | fail: +0.033 [0.020, 0.047] |
| GO: flip-to-parent share minus noise >= 10 points | fail: -1.3 [-3.1, 0.5] | fail: +3.1 [1.8, 4.4] |
| GO: S below null band; S / null mean <= 0.8 | fail; fail | fail; fail |
| Both rules: damage matched (0.8-1.25); null mean >= 0.5 | pass (0.88); pass (0.650) | pass (0.92); pass (0.683) |
| PIVOT: S inside null band | pass | pass |
| PIVOT: injected S below null band | pass | **fail** |
| Verdict for this primary | PIVOT (noise) | AMBIGUOUS |

**Joint verdict: AMBIGUOUS.**

- **Figure 1:** setup diagram (parent, child, quantized pair, traces).
- **Figure 2:** per-seed S of each null, with primary and positive control marked. `[[figure not made]]`
- **Figure 3:** S and rho by entropy decile and KL(RL||P) decile, with the same nulls. No "concentrates at forks" claim
  without a null per decile. `[[figure not made; per-decile data not yet analysed]]`
- **Replication:** P4 and C1 have no output-level result.
- **Table 6 / Figure 4 (E2, if run):** accuracy and length for the E2 variants, B, D, the parent-versus-child difference
  and the verdict, with k and the noise amplitude. `[[...]]`

### 4.3 Exploratory, not pre-registered (label if added)
Flips by RL margin and parent-token rank; reverse flips; nulls from the real rounding error (2611.22186); a
function-level permuted-delta arm; share of the update in unquantized parameters.

## 5. Limitations
**Scope.**
- One pair of 1.5B models from one family, no replication. 64 traces from one sampling seed.
- E1 traces are sampled from the full-precision RL child, so claims hold on these outputs only; this may favour
  positions where the child differs. 17 of 64 hit the length cap. Teacher forcing measures next-token distributions,
  not accuracy or length on free generation.
- S is a share of the output difference that remains, not evidence that the same behaviour survives. 1 - S is not all
  movement toward the parent (RTN-W3: 1 - S = 0.29, rho = 0.14).
- Only block linear weights are quantized; updates in embeddings, norms, biases and head stay and put a floor on S.
- Weight-only fake quantization; no activation or KV-cache quantization; no claim about speed.
- GPTQ is calibrated on WikiText-2; calibration text can change output length (2612.01177).
- P1's child is stored in float32 and its parent in bf16, so d includes precision differences. The two P1 models' own
  chat templates also differ, and the parent is run on the child's prompts.

**What the E1 results can and cannot say.**
- The RTN-W3 noise reading does not exclude small erasure: the control shows only that removing 25% of the weight update
  is detected, which is not the same as removing 25% of the output difference.
- **The RTN-W3 comparison is not tightly damage-matched.** Every dithered seed damages the parent more than plain RTN
  (parent KL 0.125-0.146 against 0.118), inside the pre-set window. A tighter match could close part of the gap between
  0.708 and the dithered mean of 0.650; no damage-matched dithered run was made.
- RTN-W3 is inside the one-seed prediction band but above the t-interval of the dithered mean ([0.625, 0.676]). No
  non-inferiority margin was set, so this is not an equivalence test.
- Seed spread is larger than the trace intervals (dithered RTN sd 0.053, dithered GPTQ 0.078): do not compare single
  runs or methods using trace intervals.
- The 3-bit drop is not shown to be specific to rounding: weight noise gives a similar S (0.665).
- The GPTQ band uses one calibration draw, so it omits calibration variance. The verdict uses the mean of the three GPTQ draws; the injected control and the null band use one draw.
- GPTQ is slightly above weight noise in rho and flip-to-parent share. Weight noise is not shaped like GPTQ's error and
  these intervals omit seed spread, so this is not evidence of reversion.
- There is no function-level control with a permuted update, so nothing here is shown to be special to RL.
- Unbiased nulls do not reproduce the structure of real rounding error (2611.22186).
- Flip-to-parent is confounded by margins (the parent's token may simply be the RL child's runner-up).

**E2.**
- One noise draw and one GPTQ calibration; intervals cover problems (and their samples) only.
- Damage is matched on the parent, on GSM8K, with KL over the top 32 tokens plus tail; the child's damage is not
  recorded.
- The parent starts at lower accuracy than the child, so it has a different amount to lose.
- A "noise" verdict can also mean neither quantizer changed much: show GPTQ's own loss next to it.
- How k is chosen from the observed gap has no written numeric rule.

**Search.** Preprints appear often; rerun the prior-art search before submission.

## 6. Outcome: ambiguous
The GO (H-erase) and joint PIVOT (H-noise) outcome texts are retired: neither rule was met on P1.
- **Claim:** measurements only, with every condition's pass or fail (Table 4). On these 64 outputs of this pair, at
  3 bits about 70% of the RL-vs-parent output difference is kept. RTN-W3 reads as noise; GPTQ-W3 could not be decided,
  because with 5 dithered seeds its null band (single seeds 0.58-0.79) was too wide for the injected erasure to fall
  below it. The Table 1 weight-level results stand as descriptive observations.
- **Abstract sentence:** "Our pre-registered test did not separate erasure from noise because one of its two primaries,
  GPTQ, could not have detected removal of 25% of the weight update."
- **4 bits, descriptive only:** S was 0.951 (RTN), 0.921-0.933 (GPTQ, three draws; mean 0.926) and 0.918-0.978 (weight noise).
- **Follow-up:** no extra seeds were added. The pre-registered step for an ambiguous result (N = 128 once, add
  P4) has not been run, and the paper must say so. N = 128 needs a fresh run that does not fit one session as coded.
- **Do not claim:** "no erasure", "quantization only adds noise", or anything about accuracy. Do not move thresholds
  after seeing data, or present secondary or exploratory numbers as the verdict.
- **Venue:** short paper or workshop paper on the protocol and its limits. The positive control was detected for one of
  the two primaries only.
- **Next:** `[[E2: generation with damage-matched noise; not run]]` `[[E3: method; not designed or run, and E1 shows no
  erasure that would motivate the parent-referenced variant]]`
