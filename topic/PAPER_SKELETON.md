# Paper skeleton (topic A)

Status 2026-12-23: skeleton only. **No function-level result exists.** Text in `[[...]]` is a placeholder; fill it only
from our own full-run outputs (not smoke or toy runs), with seeds and intervals. `EXPERIMENTS.md` 1.5 with A1-A7 decides
the E1 outcome section (delete the other two); E2 follows section 2 with E2-A1 and E2-A2.

## Working title
*Does Low-Bit Quantization Undo Reinforcement Learning? A Controlled Test on Reasoning Models*

- GO: *Low-Bit Quantization Partly Reverts RL Fine-Tuning in Reasoning Models* (only after replication)
- PIVOT: *No Detected Extra Loss of the RL Update Beyond Unbiased Noise Under 3-Bit Quantization*
- Ambiguous: *How Much of an RL Update Survives Low-Bit Quantization?*

## Abstract template
RL fine-tuning changes the weights of a reasoning model by amounts that can be far smaller than a low-bit quantization
step. We ask whether 3-bit and 4-bit post-training quantization removes that change and moves the model back toward its
pre-RL parent, or only adds noise. On the same reasoning traces we compare the RL model and its parent, each quantized
the same way, against unbiased null quantizers and a positive control with part of the update removed. We measure how
much of the RL-vs-parent output difference survives (S), the pull toward the parent (rho) and argmax flips at positions
where the two models disagree. On [[pair(s)]], with RTN and GPTQ at 3 bits, S was [[value, CI]] against a null band of
[[low, high]], and rho was [[value, CI]] against [[null]]. [[Outcome sentence from the matching section below.]] [[If E2
is run: generation accuracy against damage-matched noise.]] [[One sentence on scope: pairs, traces, seeds.]]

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
   - Comparison with unbiased null bands, a damage-match check and an injected-erasure positive control.
   - [[If E2 is run: generation accuracy read against damage-matched noise on both the RL model and its parent.]]
   - Flip-to-parent counts at RL-vs-parent disagreement positions.
   - [[RL vs SFT from the same parent: at function level ONLY if P4 and C1 are run. Not in the P1 run.]]
7. Result in one paragraph: [[from the outcome section]].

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
| GPTQ-W3 calibrated on held-out RL traces (A6) | [[1, if the add-on run is made]] | report only, no null of its own |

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
- **Variants:** RL, P, RL-GPTQ-W3, RL-noise-W3, RL-RTN-W3, RL-GPTQ-W4, P-GPTQ-W3, P-noise-W3. GPTQ is calibrated on
  WikiText-2, one calibration draw.
- **Data and decoding:** MATH-500 (primary) and AIME 2024/2025 (secondary), same prompt, T 0.6, top-p 0.95, up to 8,192
  new tokens (to be capped for the 4K-context P4 and C1); float32 generation with fake-quantized weights.
- **Damage-matched noise (E2-A1):** the noise amplitude is scaled until mean per-token KL(FP parent || noisy parent) is
  within 5% of GPTQ-W3's on the parent. It is measured on traces the full-precision parent samples for 16 GSM8K
  problems, and the same amplitude is applied to the child. One noise draw.
- **Order and sampling (E2-A2):** run RL and P first; go on only if the accuracy gap's 95% CI excludes 0. Samples are
  drawn one round (one per problem) at a time; k is chosen from the observed gap and may only be raised (planned k = 4
  for MATH-500, 16 for AIME). No accuracy verdict while MATH-500 is incomplete.
- **Readout:** B = (m_Q - m_RL) / (m_P - m_RL) for accuracy and length, with a paired problem bootstrap, and D = B_GPTQ
  - B_noise on MATH-500 accuracy. Problem-level flip-to-parent and marker counts are also reported.
- **Three-way verdict on D:**
  - *specific*: CI of D above 0 **and** the CI of (RL_GPTQ - RL_noise) - (P_GPTQ - P_noise) on accuracy below 0. If only
    the first holds: "not shown RL-specific".
  - *less than noise*: CI of D below 0.
  - *noise (H-noise)*: CI includes 0 and lies within +/-0.25.
  - Anything else is inconclusive: add samples.
- **Other rules:** if RL-GPTQ-W4 loses under 1 point (CI within +/-2.4), W4 has nothing to fix. For the length-RL pair
  P2 only: B_length > 0.3 with the CI of D above 0 supports H-erase.

### 3.8 Amendment history (details in an appendix)
A1-A3 tightened E1's rules before function-level data on a real model (P1 weight-level numbers were seen; no threshold
comes from them). A4 loosened PIVOT, by the owner's decision, before the full run, because pure noise could not meet the
old rule. A5 moved to float32 after a smoke run failed a sanity check (its output had been seen; it sets no rule). A6
added a report-only arm; A7 fixed P4 as replication. Two further loosenings (drop the flip condition; GPTQ only against
dithered GPTQ) were not adopted. E2-A1 and E2-A2 predate any E2 data.

### 3.9 Deviations from the plan (keep this list current)
pi_H uses calibration (WikiText) activations, not RL traces. GPTQ is our own minimal implementation (matched against
`gptqmodel` on synthetic layers only). The 16 parent-generated traces are not implemented. The trace-calibrated arm is
an add-on run. MXFP4 and NVFP4 are weight-level only in E1. The E2 plan text names vLLM and fp16; the harness generates
with `transformers` in float32. [[Record torch and transformers versions of each run.]]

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

### 4.2 Output level (all placeholders)
- **Table 2 (main):** variant | S [CI], each seed | S / null mean | null band | rho [CI] | parent KL ratio | S_injected
  / S_primary. Rows: RTN-W3, GPTQ-W3, then W4. `[[...]]`
- **Table 3:** disagreement positions: share keeping RL token / moving to parent / moving elsewhere, primary and nulls.
  `[[...]]`
- **Table 4:** GO/PIVOT conditions, pass or fail per primary (including the second primary's damage match and
  saturation); sanity gate values. `[[...]]`
- **Figure 1:** setup diagram (parent, child, quantized pair, traces).
- **Figure 2:** per-seed S of each null, with primary and positive control marked. `[[...]]`
- **Figure 3:** S and rho by entropy decile and KL(RL||P) decile, with the same nulls. No "concentrates at forks" claim
  without a null per decile. `[[...]]`
- **Table 5 (if run):** replication on P4, shown with its stored-precision limit; C1 at matched |d|/step. `[[...]]`
- **Table 6 / Figure 4 (E2, if run):** accuracy and length for the E2 variants, B, D, the parent-versus-child difference
  and the verdict, with k and the noise amplitude. `[[...]]`

### 4.3 Exploratory, not pre-registered (label if added)
Flips by RL margin and parent-token rank; reverse flips; nulls from the real rounding error (2611.22186); a
function-level permuted-delta arm; share of the update in unquantized parameters.

## 5. Limitations
**Scope.**
- One main pair of 1.5B models from one family; [[replications]]. P4 has the stored-precision limit of 3.1.
- E1 traces come from the full-precision RL child, so claims hold on child-generated contexts only. Teacher forcing
  measures next-token distributions, not accuracy or length on free generation.
- Only block linear weights are quantized; updates in embeddings, norms, biases and head stay and put a floor on S.
- Weight-only fake quantization; no activation or KV-cache quantization; no claim about speed.
- GPTQ is calibrated on WikiText-2; calibration text can change output length (2612.01177).
- P1's child is stored in float32 and its parent in bf16, so d includes precision differences. The two P1 models' own
  chat templates also differ, and the parent is run on the child's prompts.

**What the E1 verdict can get wrong.**
- PIVOT does not exclude small erasure: the control shows only that removing 25% of the weight update is detected.
  Removing 25% of the weights' update is not the same as removing 25% of the output difference.
- The primary is deterministic and its null is dithered; an offset between them can hide or fake a small effect.
- A GO would not show the loss is special to RL: generic rounding could shrink any update of this size, and no
  function-level control with a permuted update exists.
- The GPTQ band uses one calibration draw, so it omits calibration variance.
- GPTQ is also compared with weight noise that is not GPTQ-shaped, which may make its GO hard to reach (the looser rule
  was not adopted).
- Unbiased nulls do not reproduce the structure of real rounding error (2611.22186).
- Flip-to-parent is confounded by margins (the parent's token may simply be the RL child's runner-up) and is noisy
  across seeds. So a missed GO does not prove there is no erasure.

**E2.**
- One noise draw and one GPTQ calibration; intervals cover problems (and their samples) only.
- Damage is matched on the parent, on GSM8K, with KL over the top 32 tokens plus tail; the child's damage is not
  recorded.
- The parent starts at lower accuracy than the child, so it has a different amount to lose.
- A "noise" verdict can also mean neither quantizer changed much: show GPTQ's own loss next to it.
- How k is chosen from the observed gap has no written numeric rule.

**Search.** Preprints appear often; rerun the prior-art search before submission.

## 6. Outcome A: GO (H-erase)
Use only if a primary passes every condition **and** the replication passes.
- **Claim:** at 3 bits, [[quantizer]] loses more of the RL-vs-parent output difference than damage-matched unbiased
  nulls, and moves toward the parent, on P1 and on P4 (state P4's stored-precision limit in the same paragraph).
- **Abstract sentence:** "S was [[S / null mean]] times that of the unbiased null at matched damage."
- **Do not claim:** that all RL gains are lost, that this holds for all quantizers, that the loss is special to RL, or
  an accuracy effect without E2. A passing RTN with a non-passing GPTQ is a claim about RTN only.
- **Next:** E2; then E3, a parent-referenced method (GPTQ weighted by KL(RL||parent), INT scale search preserving the
  update). It must beat RTN, AWQ, GPTQ (generic and self-trace), QWER-style weights (2612.01177 v1; W3-cl in v2),
  FisherQuant (2612.33476), QuantLRM and DAQ ported to INT. The method is a small step from existing ones.
- One pair passing and replication failing is **not** a GO: report it as ambiguous.

## 7. Outcome B: PIVOT (H-noise)
- **Claim:** on [[pair]], both 3-bit primaries keep as much of the RL-vs-parent difference as unbiased nulls of matched
  damage, within [[band width]]; the same test detected the injected erasure (25% of the weight update). The PIVOT rule
  tests S only: report rho against the nulls, and claim no pull (or lack of it) that rho does not show.
- **Abstract sentence:** "We detected no loss of the RL update beyond what unbiased quantization noise produces, at the
  resolution of a control that removes 25% of the weight update."
- **Do not claim:** "no erasure" (only nothing this test can resolve), or that quantization "drowns" RL behavior. The
  drowning framing needs E2 to show that accuracy or length gains are actually lost.
- **Next:** E2 with the damage-matched noise control. If gains are lost, study the update's signal-to-noise ratio and
  allocate precision by it (E3 SNR variant; baselines include QuantLRM and QWER-style weights).

## 8. Outcome C: ambiguous
Follow the rule first: N = 128 once, add P4. If still ambiguous:
- N = 128 forces a fresh run and does not fit one session as coded; shard it first, without changing settings.
- **Claim:** measurements only, with every condition's pass or fail, and which one blocked a verdict (effect between
  thresholds, primaries disagree, unmatched damage, saturated null, positive control not detected, failed replication).
  The Table 1 weight-level results stand as descriptive observations.
- **Abstract sentence:** "Our pre-registered test did not separate erasure from noise because [[condition]]."
- **Do not:** move thresholds after seeing data, or present secondary or exploratory numbers as the verdict.
- **Venue:** short paper or workshop paper on the protocol and its limits, if the positive control worked.

If the sanity gate fails, none of A-C applies: debug and report no result.
