# Paper skeleton (topic A)

Status 2026-12-23: skeleton only. **No function-level result exists.** Text in `[[...]]` is a placeholder; fill it
only from our own run outputs, with seeds and intervals. The rules in `EXPERIMENTS.md` 1.5 with A1-A5 decide which
outcome section is used. Delete the other two.

## Working title

*Does Low-Bit Quantization Undo Reinforcement Learning? A Controlled Test on Reasoning Models*

- GO: *Low-Bit Quantization Partly Reverts RL Fine-Tuning in Reasoning Models* (only after replication)
- PIVOT: *No Extra Loss of the RL Update Beyond Unbiased Noise Under 3-Bit Quantization*
- Ambiguous: *How Much of an RL Update Survives Low-Bit Quantization?*

## Abstract template

RL fine-tuning changes the weights of a reasoning model by amounts that can be far smaller than a low-bit
quantization step. We ask whether 3-bit and 4-bit post-training quantization removes that change and moves the model
back toward its pre-RL parent, or only adds noise. On the same reasoning traces we compare the RL model and its
parent, each quantized the same way, against unbiased null quantizers and a positive control with part of the update
removed. We measure how much of the RL-vs-parent output difference survives (S), the pull toward the parent (rho)
and argmax flips at positions where the two models disagree. On [[pair(s)]], with RTN and GPTQ at 3 bits, S was
[[value, CI]] against a null band of [[low, high]], and rho was [[value, CI]] against [[null]]. [[Outcome sentence
from the matching section below.]] [[One sentence on scope: pairs, traces, seeds.]]

## 1. Introduction (outline)

1. RL fine-tuning is used to build reasoning models, and quantization is used to deploy them.
2. Reason for concern: RL updates are reported to be small and to sit on low-magnitude weights (2505.11711,
   2507.17107, 2511.08567); low-bit quantization is reported to bring back unlearned knowledge (2410.16454).
3. Reason for doubt: unbiased rounding keeps a small update in expectation (dither; lemma stated in 2611.38614).
4. So "the quantized model got worse" or "looks more like the parent" does not show reversion. Noise alone can raise
   entropy (2510.11696) and can shrink the measured output difference. The direction of noise effects on entropy is
   not settled: 2612.33476 reports MXFP4 RTN lowering entropy at high-entropy forks.
5. Question: relative to an unbiased quantizer doing the same damage, is the RL update lost more?
6. Contributions (keep only those the results support):
   - An output-space measurement for RL-tuned reasoning models with the parent quantized the same way.
   - Comparison with unbiased null bands, a damage-match check and an injected-erasure positive control.
   - Flip-to-parent counts at RL-vs-parent disagreement positions.
   - [[RL vs SFT from the same parent: ONLY if P4 and C1 are run. Not in the P1 run.]]
7. Result in one paragraph: [[from the outcome section]].

Wording rule: say "we found no paper doing this in a logged search", never "no prior work exists".

## 2. Related work

Read depth varies (full, partial, abstract only; see `survey/`). Re-read each cited claim before submission.

**Quantization of reasoning models.** Prior work benchmarks low-bit reasoning models and reports damage that
depends on bit width and model size, often with longer outputs (2504.04823, 2505.11574, 2606.25519, 2612.11997).
Damage is reported to concentrate on hesitation or branch positions (2606.00206), and calibration data affects output
length (2612.01177, v2). These studies take the quantized model's own full-precision version as reference. We add the
pre-RL parent as a second reference.

**RL, then quantization.** 2511.15694 applies GRPO and then quantizes, and reports that part of the reward gain is
lost; we found no quantized parent or weight-change analysis in what we read. 2509.18382 quantizes a length-control
RL model. 2504.04823 already compares quantization loss for an RL model and a distilled model said to share a base
(accuracy only), so an RL-vs-SFT contrast is not wholly new. 2601.14888 studies quantization-aware training for
reasoning models.

**Does quantization undo fine-tuning?** This question and design have precedents, and we do not claim them.
2608.06564 tests whether 3-bit quantization partly undoes instruction tuning, using matched base builds and
first-token margins, and rejects this as a general account. 2603.22324 reads a drop in one style score after FP8
quantization as movement toward the base model. 2612.06673 quantizes both original and edited models (abliteration)
and reads the interaction against noise floors. 2611.00665 quantizes the base and a fine-tuned model, uses a
size-matched noise control, reports that the weight-level update is almost entirely kept in direction while behavior
still shifts. For unlearning, 2410.16454, 2605.15138, 2602.13151 and 2605.02196 study small updates lost under
quantization. 2605.15208 reports bias appearing at low bits without testing a base model. We differ by studying
RL-tuned reasoning models, measuring per token along long traces, and comparing with null bands.

**Why small updates may survive or vanish.** The dither argument is not ours: 2611.38614 states it as a lemma and
credits Schuchman (1964; not opened) and Gray and Stockham (1993; not opened). Its lemma assumes |update| below the step and a rounding phase that is uniform and independent of
the update, which it calls a heuristic modelling assumption. It also shows a failure case: updates
concentrated on near-zero weights can fall into one quantization cell (their setting is unlearning). Merging a small
update into an already low-precision release loses much of it (2611.32064, 2609.04526); our releases are not on the
quantization grid. 2611.22186 finds that shuffled or Gaussian copies of a quantization error do not reproduce the
real error's effect, which limits what any unbiased null can show.

**What RL changes.** Besides the sparsity results above, RL solutions are reported to stay close to the base in KL
(2509.04259), RL is reported to act mainly on high-entropy fork tokens (2506.01939), and much of the gain to sit in
the few tokens where RL and base disagree (2610.24663). Random weight changes of the same size also change outputs
mostly where the base is uncertain (2612.00364), which is why we need matched nulls.

**Quantizers that use the fine-tuning change.** QuantLRM (2602.02581) turns fine-tuning updates into channel
importance inside AWQ-style scaling. DAQ (2603.22324) searches FP8 scales that preserve the update. AAQ
(2511.07842) uses a parent-contrastive loss for safety. Token-weighted GPTQ Hessians exist (2503.01820, 2612.01177,
2609.17890 for pruning). In 2612.01177 the KL weighting was the method of v1; v2 keeps it only as an exploratory control
(W3-cl) inside a study of calibration data. We propose no method unless E1 shows erasure.

The two standard baselines: GPTQ (2210.17323, v2) quantizes layer by layer using approximate second-order information,
with 128 C4 segments of 2,048 tokens for calibration in its experiments; AWQ (2306.00978, v6) protects salient channels,
found from activation statistics, by per-channel scaling without backpropagation. Both read in part. Our E1 GPTQ is a
minimal implementation calibrated on WikiText-2, not either paper's setup.

**Not opened, could matter.** A blog post reporting an informal flip-to-parent count, and a workshop paper
("Quantization does not undo abliteration", Kim, Jo and Kim; ARTMAN at ACSAC 2026, listed as to appear) known only through
2612.06673. That paper reports that Kim et al. quantized rank-1 edits of two 7-8B models with GPTQ, AWQ, GGUF, NF4 and
round-to-nearest, found no quantizer restored refusal, and argued that a full-magnitude edit is kept in expectation.
Second-hand; do not cite it as read. Its artifact DOI (10.5281/zenodo.24269294) is on a host this session could not reach.
Open both first.

## 3. Method (E1, as pre-registered)

### 3.1 Models
P1: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (parent) to `agentica-org/DeepScaleR-1.5B-Preview` (RL child).
Planned replication and contrast: P4 (Qwen2.5-Math-1.5B to Oat-Zero, RL) with C1 (same parent to R1-Distill, SFT),
or P2 (DeepScaleR to L1, length RL). Report the pinned revisions of each run.

### 3.2 Hypotheses
- H-erase: low-bit PTQ removes the RL update more than an unbiased quantizer does, pulling toward the parent.
- H-noise: the update is kept in expectation and only noise is added. Noise alone predicts S < 1 and rho > 0, so
  every quantity is read against a null, never against 1 or 0.

### 3.3 Weight level (a check, not a contribution)
196 block linear layers, group size 128. INT8/4/3/2 RTN, MXFP4, NVFP4. With d = W_RL - W_P, projection retention
pi = <Q(W_RL) - W_P, d> / ||d||^2. Controls: d permuted within rows; uniform noise of RTN's error variance.
Exploratory (A2): the same with the parent quantized (T), against a dithered quantizer, split by |W_P|/step.

### 3.4 Output level
64 MATH-500 problems, one trace each from the full-precision RL child (T 0.6, top-p 0.95, up to 4,096 tokens).
All variants are teacher-forced on these tokens, in float32 (A5). Distributions are stored on the RL child's top-256
tokens plus a tail bin.

With c = log-probs centred under the RL child's distribution and qR, qP the quantized child and parent:
- S = <c_qR - c_qP, c_R - c_P> / ||c_R - c_P||^2 (1 = difference kept).
- rho = <c_qR - c_R, c_P - c_R> / ||c_P - c_R||^2 (0 = no pull toward the parent).
- Flip-to-parent share: among disagreement positions (RL and parent argmax differ) where quantization changed the
  argmax, the share that moved to the parent's token.
- Also: entropy change; secondary index R = KL(q||RL) / (KL(q||RL) + KL(q||P)).

Ratio of sums per trace, then mean over traces; 95% trace bootstrap (10,000). Buckets: entropy deciles, KL(RL||P)
deciles, disagreement positions.

### 3.5 Variants and controls
| Variant | Seeds | Role |
|---|---|---|
| RTN-W3 | deterministic | primary |
| GPTQ-W3 (WikiText-2 calibration) | 3 calibration draws | primary |
| RTN-W4, GPTQ-W4 | as above | secondary (no null band, so no verdict) |
| noise-W3, noise-W4 | 3 | RTN-variance noise added to weights |
| dithered RTN-W3 | 19 | null band for RTN-W3 |
| dithered GPTQ-W3 | 5 | null band for GPTQ-W3 |
| RTN-W3, GPTQ-W3 on child with 25% of update removed | as primary | positive control |
| RTN-W8; second full-precision pass | - | sanity |

Noise and dithered RTN give the same error distribution for one model; passing both is not two independent tests.

### 3.6 Decision rules (fixed before the full run)
- **Sanity gate (otherwise stop):** INT8 S >= 0.95 and |rho| <= 0.02; second pass |S - 1| and |rho| <= 0.001;
  run-precision update has cosine >= 0.99 with the stored update.
- **GO, per primary, all of:** S <= 0.8 with CI excluding 1; rho minus noise-W3 >= 0.05 (paired CI excluding 0);
  S below noise-W3 and dithered RTN-W3 (paired); flip-to-parent share minus noise-W3 >= 10 points; S below the
  null band; S / mean null S <= 0.8; parent KL ratio primary/null within 0.8-1.25; mean null S >= 0.5.
- **GO overall:** one primary meets all and the other's S is not above its null mean; then every condition again on
  P4 or P2 with unchanged settings.
- **PIVOT, on both primaries:** S inside the null band, damage matched, null not saturated, positive control below
  the band.
- **Ambiguous:** anything else. N goes to 128 (run once, final) and P4 is added.
- Null band: mean +/- t(0.975, K-1) * sd * sqrt(1 + 1/K) over the K null seeds' S. An unmatched pair may be rerun
  with a rescaled null.

### 3.7 Amendment history (report in an appendix)
A1-A3 tightened the rules before function-level data on a real model (P1 weight-level numbers were seen before A3;
no threshold comes from them). A4 redefined PIVOT, a loosening adopted by the project owner before the full run and
before smoke output was read, because pure noise could not meet the old rule. A5 moved to float32 after a smoke run
failed a sanity check; its function-level output had been seen and sets no rule. Two further loosenings (drop the
flip condition; compare GPTQ only with dithered GPTQ) were not adopted. Toy-model tests motivated A1, A3 and A4.

### 3.8 Deviations from the plan (keep this list current)
pi_H uses calibration (WikiText) activations, not RL traces. GPTQ is our own minimal implementation. The second
GPTQ calibration on RL traces and the 16 parent-generated traces are not implemented. FP4 is weight-level only in
the current run.

## 4. Experiments

### 4.1 Weight level, pair P1 (measured)
One pair, CPU. Intervals are 95% bootstrap over the 196 matrices and do not cover pair-to-pair variation.
Source: `results/e1-weights-local/`.

**Table 1.**

| Quantizer | pi | pi - permuted-delta pi | pi - noise pi | median RTN error / update norm |
|---|---|---|---|---|
| INT8 | 1.000 [1.000, 1.001] | +0.0001 [-0.0003, +0.0004] | +0.0004 [+0.0000, +0.0007] | 5 |
| INT4 | 1.011 [1.007, 1.016] | -0.0025 [-0.0089, +0.0040] | +0.0093 [+0.0031, +0.0155] | 85 |
| INT3 | 1.023 [1.010, 1.035] | -0.0031 [-0.0180, +0.0117] | +0.0166 [-0.0017, +0.0341] | 181 |
| INT2 | 1.009 [0.949, 1.056] | -0.019 [-0.079, +0.030] | +0.021 [-0.053, +0.078] | 417 |
| NVFP4 | 1.006 [0.992, 1.019] | +0.006 [-0.002, +0.013] | n/a | 76 |

MXFP4 is left out: on this pair its value is a storage artifact (bf16 parent values on rounding midpoints), not
retention.

Text: no weight-level sign of erasure (pi is not below 1), and the real update is kept about as well as a permuted
one (the gap to the noise control is small but above zero at INT8 and INT4). The update is tiny (median relative weight change 0.12%; median |d|/step about 0.002 at INT4). Few weights change
grid level (0.3% at INT4, 5% at INT8); of those, 96% and 98% move in the direction of the RL change. This is what
dithering predicts, so it was a weak test, and it does not show that behavior survives.

### 4.2 Output level (all placeholders)
- **Table 2 (main):** variant | S [CI] | S / null mean | null band | rho [CI] | parent KL ratio | positive-control S.
  Rows: RTN-W3, GPTQ-W3, then W4. `[[...]]`
- **Table 3:** disagreement positions: share keeping RL token / moving to parent / moving elsewhere, primary and
  nulls. `[[...]]`
- **Table 4:** GO/PIVOT conditions, pass or fail per primary; sanity gate values. `[[...]]`
- **Figure 1:** setup diagram (parent, child, quantized pair, traces).
- **Figure 2:** per-seed S of each null, with primary and positive control marked. `[[...]]`
- **Figure 3:** S and rho by entropy decile and KL(RL||P) decile, with the same nulls. No "concentrates at forks"
  claim without a null per decile. `[[...]]`
- **Table 5 (if run):** replication on P4/P2; RL vs SFT (C1) at matched |d|/step. `[[...]]`
- **Table 6 / Figure 4 (E2, if run):** MATH-500 accuracy and length for parent, RL, quantized and noise variants,
  with the behavioral reversion index B = (m_Q - m_RL) / (m_P - m_RL). `[[...]]`

### 4.3 Exploratory analyses proposed, not pre-registered (label as such if added)
Flips binned by RL margin and parent-token rank; reverse flips (quantized parent to RL token); nulls built from the
real rounding error (2611.22186); self-trace GPTQ calibration; share of the update in unquantized parameters.

## 5. Limitations
- One main pair of 1.5B models from one family; [[replications]]. 64 traces from MATH-500.
- Traces come from the full-precision RL child, so claims hold on child-generated contexts only.
- Teacher forcing measures next-token distributions, not accuracy or length on free generation.
- Only block linear weights are quantized; updates in embeddings, norms, biases and head stay and put a floor on S.
- Weight-only fake quantization; no activation or KV-cache quantization; no claim about speed.
- Unbiased nulls do not reproduce the structure of real rounding error (2611.22186).
- Flip-to-parent is confounded by margins: the parent's token may simply be the RL child's runner-up. The measure is
  also noisy across seeds. So a missed GO does not prove there is no erasure.
- GPTQ is compared with weight-noise controls that are not GPTQ-shaped (the looser rule was not adopted).
- The child is stored in float32 and the parent in bf16; this produced the MXFP4 artifact and may matter elsewhere.
- Calibration text can change output length (2612.01177).
- Removing 25% of the weight update is not the same as removing 25% of the output difference.
- Search limits: preprints appear often; rerun the prior-art search before submission.

## 6. Outcome A: GO (H-erase)
Use only if a primary passes every condition **and** the replication passes.
- **Claim:** at 3 bits, [[quantizer]] loses more of the RL-vs-parent output difference than damage-matched unbiased
  nulls, and moves toward the parent, on [[two pairs]].
- **Abstract sentence:** "S was [[S / null mean]] times that of the unbiased null at matched damage."
- **Do not claim:** that all RL gains are lost, that this holds for all quantizers, or an accuracy effect without E2.
  A passing RTN with a non-passing GPTQ is a claim about RTN only.
- **Next:** E2; then E3, a parent-referenced method (GPTQ weighted by KL(RL||parent), INT scale search preserving
  the update). It must beat RTN, AWQ, GPTQ (generic and self-trace), QWER-style weights (2612.01177 v1; W3-cl in v2), FisherQuant
  (2612.33476), QuantLRM and DAQ ported to INT. The method is a small step from existing ones.
- One pair passing and replication failing is **not** a GO: report it as ambiguous.

## 7. Outcome B: PIVOT (H-noise)
- **Claim:** on [[pair]], both 3-bit primaries keep as much of the RL-vs-parent difference as unbiased nulls of
  matched damage, within [[band width]]; the same test detected the injected erasure. The PIVOT rule tests S only:
  report rho against the nulls, and claim nothing about pull toward the parent that rho does not show.
- **Abstract sentence:** "We found no loss of the RL update beyond what unbiased quantization noise produces."
- **Do not claim:** "no erasure at all" (only nothing this test can resolve), or that quantization "drowns" RL
  behavior. The drowning framing needs E2 to show that accuracy or length gains are actually lost.
- **Next:** E2 with the noise control. If gains are lost, study the update's signal-to-noise ratio and allocate
  precision by it (E3 SNR variant; baselines include QuantLRM and QWER-style weights).

## 8. Outcome C: ambiguous
Follow the rule first: N = 128 once, add P4. If still ambiguous:
- **Claim:** measurements only, with every condition's pass or fail, and which one blocked a verdict (effect between
  thresholds, primaries disagree, unmatched damage, saturated null, positive control not detected, failed
  replication). The Table 1 weight-level result stands as a single-pair observation.
- **Abstract sentence:** "Our pre-registered test did not separate erasure from noise because [[condition]]."
- **Do not:** move thresholds after seeing data, or present secondary or exploratory numbers as the verdict.
- **Venue:** short paper or workshop paper on the protocol and its limits, if the positive control worked.

If the sanity gate fails, none of A-C applies: debug and report no result.
