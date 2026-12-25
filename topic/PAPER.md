# How Much of an RL-vs-Parent Output Difference Survives Low-Bit Quantization? A Null-Controlled Protocol and Its Limits

*Anonymous submission. Language-model assistance was used in this work.*

## Abstract
An RL fine-tuned reasoning model can differ very little in its weights from the model it started from (on the pair studied here, a median relative difference of 0.12% per matrix). We ask whether 3-bit post-training quantization removes
the difference between the RL model and its pre-RL parent, or only adds noise. On the same reasoning traces we compare the two models, each quantized the same way, against unbiased null quantizers and
a positive control with 25% of the weight update removed. On one pair of 1.5B models and 64 traces sampled from the RL model, the share S of the RL-vs-parent output difference that was kept at 3 bits
was 0.708 [0.692, 0.724] for round-to-nearest (RTN; null band [0.537, 0.764], 19 seeds) and 0.684 [0.660, 0.707] for GPTQ (3 calibration draws pooled; null band [0.447, 0.920], 5 seeds). The pull
toward the parent, rho, was 0.139 [0.106, 0.171] and 0.190 [0.159, 0.218], against 0.168 [0.136, 0.198] for weight noise. The joint pre-registered verdict is ambiguous: the GPTQ arm had no power to
detect the injected removal, and RTN meets the PIVOT (noise) criteria only under a rule that was loosened before the run. The pre-registered follow-up was not run. At 4 bits, descriptively, 92-95% of
the difference was kept by RTN and GPTQ, and 94% by weight noise. The two released checkpoints also differ in storage precision and chat template, so the difference is not the RL update
alone. All results concern next-token distributions under teacher forcing, not accuracy or behaviour.

## 1. Introduction
RL fine-tuning is used to build reasoning models, and quantization is used to deploy them. RL updates are reported to be sparse [2505.11711, 2507.17107] and to favour low-magnitude weights
[2511.08567], and low-bit quantization is reported to bring back unlearned knowledge [2410.16454]. This raises the question of whether quantization undoes RL.

There is also reason for doubt. Unbiased (dithered) rounding keeps a small update in expectation [2611.38614]. A quantized model that does worse, or looks more like its parent, therefore does not by
itself show reversion. Noise alone can raise entropy [2510.11696] and can shrink the measured output difference; the direction of entropy effects is not settled, since MXFP4 RTN is also reported to
lower entropy at high-entropy forks [2612.33476].

We therefore ask: relative to an unbiased quantizer doing comparable damage, is more of the RL-vs-parent output difference lost? We say "RL-vs-parent difference" rather than "RL update" because the
released checkpoints also differ in storage precision and chat template (Section 5). We contribute:

- an output-space measurement for an RL-tuned reasoning model, with the parent quantized the same way;
- decision rules with unbiased null bands, a damage-match check and an injected-removal positive control, which was detected for RTN but not for GPTQ;
- measurements on one model pair, including which argmax token is chosen where the RL model and parent disagree.

This is a protocol report with one inconclusive case. It is not evidence about RL updates in general, and not a finding that nothing is lost. We propose no new quantization method, and we make no
claim that any effect is, or is not, specific to RL.

## 2. Related work
Our reading depth varied across these papers (full, partial or abstract only). We found no paper doing exactly this comparison for RL-tuned reasoning models in a logged search, which is not
exhaustive.

**Quantized reasoning models.** Low-bit damage is reported to depend on bit width and model size [2504.04823,
2505.11574]. Longer outputs or failures to terminate are reported at aggressive settings [2504.04823, 2606.25519,
2612.11997], and calibration data affects output length [2612.01177]. Divergence from the full-precision model is
reported to be largest where next-token entropy is high, with quantized models over-sampling hesitation words there
[2606.00206]. We add the pre-RL parent as a second reference.

**RL, then quantization.** Part of a GRPO reward gain is reported lost after quantization [2511.15694]; we found no quantized parent or weight-change analysis in what we read. A length-control RL
model has been quantized [2509.18382]. Quantization loss has been compared for an RL and a distilled model said to share a base, on accuracy [2504.04823], so an RL-versus-SFT contrast is not wholly
new.

**Does quantization undo fine-tuning?** The question and design have precedents, and we do not claim them. Whether 3-bit quantization partly undoes instruction tuning has been tested on 3-bit
whether-to-call decisions with matched base builds, and rejected as a general account [2608.06564], although its authors leave reversal open as a contribution in some models. A style-score drop under
FP8 has been read as movement toward the base [2603.22324]. Original and edited (abliterated) models have both been quantized and compared against noise floors [2612.06673]. A study with quantized
base and fine-tuned models and a size-matched noise control reports that the weight update is almost entirely kept in direction while behaviour still shifts [2611.00665]. Loss of unlearning
under low-bit quantization is studied, and attributed to small weight changes in [2410.16454, 2605.15138,
2602.13151]; recovery of forgotten content under INT4 is also reported for adapter-based unlearning [2605.02196].

**Why small updates may survive or vanish.** The dither argument is not ours: it is classical dither theory, restated as Lemma A.1 of [2611.38614]. For an update smaller than one step, with a rounding phase that is uniform and
independent of the update, the expected change in the quantized weight equals the update. That work also shows a failure case, where updates on near-zero weights fall into one quantization cell.
Shuffled or Gaussian copies of a quantization error do not reproduce the real error's effect [2611.22186], which limits what an unbiased null can show. Random weight changes also alter outputs mostly
where the base is uncertain [2612.00364], so matched nulls are needed.

**Baselines.** Our GPTQ is a minimal implementation of [2210.17323], calibrated on WikiText-2, not the paper's setup. Quantizers that use the fine-tuning weight change [2602.02581, 2603.22324]
or the pre-alignment model as a reference [2511.07842] already exist.

## 3. Method
### 3.1 Models and traces
The main pair, P1, is the parent `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` and its RL child `agentica-org/DeepScaleR-1.5B-Preview`. We sample one trace for each of 64 MATH-500 problems from the
full-precision child (temperature 0.6, top-p 0.95, up to 4,096 tokens). Every variant is teacher-forced on these tokens in float32. There are 163,001 generated positions, of which 11,164 are argmax
disagreements between RL model and parent; 17 traces hit the length cap. Appendix A gives the details.

### 3.2 Quantities
Let c be log-probabilities centred under the RL child's distribution, R and P the full-precision child and parent, and qR and qP their quantized versions (inner product in Appendix A).

- **S** = <c_qR - c_qP, c_R - c_P> / ||c_R - c_P||^2. A value of 1 means the difference is kept.
- **rho** = <c_qR - c_R, c_P - c_R> / ||c_P - c_R||^2. A value of 0 means no pull toward the parent.
- **Flip-to-parent share:** among disagreement positions where quantization changed the argmax, the share that moved to the parent's token.

Each is a ratio of sums per trace, then a mean over traces, with a 95% trace bootstrap (10,000 resamples). Noise alone predicts S < 1 and rho > 0, so both are read against nulls, not against 1 or 0.

### 3.3 Variants and controls
| Variant | Seeds or draws | Role |
|---|---|---|
| RTN, 3-bit | deterministic | primary |
| GPTQ, 3-bit (WikiText-2, 64 x 1,024 tokens) | 3 calibration draws, pooled | primary |
| RTN and GPTQ, 4-bit | as above | secondary, no null band |
| Uniform weight noise with RTN's error variance, 3- and 4-bit | 3 | noise control |
| Dithered RTN, 3-bit | 19 | null band for RTN |
| Dithered GPTQ, 3-bit, calibration draw 0 | 5 | null band for GPTQ |
| 3-bit RTN and GPTQ on a child with 25% of the update removed | RTN deterministic; GPTQ draw 0 only | positive control |
| INT8 RTN; second full-precision pass | - | sanity |

A null band is mean +/- t(0.975, K-1) * sd * sqrt(1 + 1/K) over the K seeds' S, a prediction interval for one more draw. Weight noise and dithered RTN have the same error distribution for one model,
so passing both is not two independent tests.

### 3.4 Pre-registered decision rules
The rules were written in an experiment plan on 2026-12-23, before any real-model data, and then amended (Table 0).
"Pre-registered" here means written in this dated plan, not filed with a public registry.

- **Sanity gate:** INT8 S >= 0.95 and |rho| <= 0.02; second pass |S - 1| and |rho| <= 0.001; the run-precision update has cosine >= 0.99 with the stored update.
- **GO (erasure), per primary, all of:** S <= 0.8 with its interval excluding 1; rho at least 0.05 above weight noise (paired interval excluding 0); S below weight noise and below dithered RTN
  (paired); flip-to-parent share at least 10 points above noise; S below the null band; S / null mean <= 0.8; parent KL, primary over null, within 0.8-1.25; null mean S >= 0.5.
- **GO overall:** one primary meets all, the other's S is not above its null mean, and every condition then holds on a second pair.
- **PIVOT (noise), on both primaries:** S inside the null band, damage matched, null mean S >= 0.5, and the positive control below the band.
- **Ambiguous:** anything else. The number of traces then goes to 128 (run once) and a second pair is added.

**Table 0: amendments** (all dated 2026-12-23; "results seen" means seen when the change was made).

| ID | Old rule to new rule | Results seen | Effect |
|---|---|---|---|
| A1 | GO: S below no control, to S below weight noise and a dithered-RTN control (paired) | toy random-weight pair only | tighter |
| A2 | adds exploratory weight measure T | toy pair only | no rule |
| A3 | adds null band, damage match 0.8-1.25, positive control, S / null <= 0.8, null mean >= 0.5, one-primary joint GO, second pass and precision checks | toy pairs; P1 weight level | tighter |
| A4 | PIVOT: "S interval includes 1 and rho within 0.03 of weight noise" (plus A3 conditions), to "S inside the null band" (plus A3 conditions). Decided by one author, 11:51 UTC | P1 weight level; no smoke or full output-level output read | **looser** |
| A5 | float16 to float32, after the precision check failed (cosine 0.986 < 0.99) | 4-trace smoke run | threshold unchanged |
| A6 | adds a report-only trace-calibrated GPTQ arm (never run) | none from the full run | no rule |
| A7 | replication pair "P4 or P2" to P4 only | no P1 output-level number | tighter |

Without A4, neither primary meets PIVOT, because both S intervals exclude 1; neither meets GO under the original or amended rule. So RTN would read ambiguous and GPTQ ambiguous. With A4, RTN meets
PIVOT and GPTQ stays ambiguous. **The joint verdict is ambiguous under every version; the RTN reading depends entirely on A4.** The reason for A4: unbiased noise alone gives S below 1 (seen on toy
pairs), so the old rule could not be met by pure noise.

### 3.5 Weight-level check
For d = W_child - W_parent on 196 block linear matrices (group size 128) we compute pi = <Q(W_child) - W_parent, d> / ||d||^2 (pre-registered) and T = <Q(W_child) - Q(W_parent), d> / ||d||^2
(exploratory). This was run on P1, on a second RL pair P4 (`Qwen/Qwen2.5-Math-1.5B` to `sail/Qwen2.5-Math-1.5B-Oat-Zero`) and on an SFT contrast C1 (the same parent to the P1 parent).

## 4. Results
### 4.1 Output level, P1
The sanity gate passed (INT8 S 0.999, rho -0.0002; second pass S 1.000, rho 0.000; update cosine 1.0). Brackets are trace bootstraps and do not include the quantizer's random draw.

**Table 1.** GPTQ rows pool 3 calibration draws.


| Variant | S | rho | parent KL | S / null mean | null band (K) | KL ratio to null | injected S |
|---|---|---|---|---|---|---|---|
| RTN-3 | 0.708 [0.692, 0.724] | 0.139 [0.106, 0.171] | 0.118 | 1.09 | [0.537, 0.764] (19) | 0.88 | 0.493, below band |
| GPTQ-3 | 0.684 [0.660, 0.707] | 0.190 [0.159, 0.218] | 0.120 | 1.00 | [0.447, 0.920] (5) | 0.92 | 0.467, **inside** |
| Noise-3 | 0.665 [0.646, 0.684] | 0.168 [0.136, 0.198] | 0.131 | - | - | - | - |
| RTN-4 | 0.951 [0.941, 0.960] | -0.006 [-0.019, 0.007] | 0.020 | - | none | - | - |
| GPTQ-4 | 0.926 [0.918, 0.935] | 0.041 [0.030, 0.052] | 0.022 | - | none | - | - |
| Noise-4 | 0.943 [0.936, 0.949] | 0.011 [0.001, 0.020] | 0.021 | - | none | - | - |

The 19 dithered RTN seeds gave mean S 0.650 (sd 0.053, range 0.515-0.750, pooled rho 0.210). The 5 dithered GPTQ seeds gave 0.713, 0.690, 0.790, 0.643 and 0.582 (mean 0.683, pooled rho 0.183). Weight
noise is itself seed-unstable at 3 bits: its three seeds gave S 0.634, 0.634, 0.729 and rho 0.248, 0.191, 0.065. The three GPTQ calibration draws gave S 0.650, 0.749, 0.652 and rho 0.221, 0.118, 0.230
(draw 0 recovered as three times the pool minus the other two).

**Table 2: decision conditions** (differences are primary minus control, paired over traces).

| Condition | RTN-3 | GPTQ-3 |
|---|---|---|
| GO: S <= 0.8, interval excluding 1 | pass | pass |
| GO: rho minus noise >= 0.05 | fail: -0.029 [-0.048, -0.010] | fail: +0.022 [0.005, 0.038] |
| GO: S below weight noise | fail: +0.042 [0.030, 0.054] | fail: +0.018 [0.004, 0.032] |
| GO: S below dithered RTN | fail: +0.057 [0.048, 0.066] | fail: +0.033 [0.020, 0.047] |
| GO: flip-to-parent minus noise >= 10 points | fail: -1.3 [-3.1, 0.5] | fail: +3.1 [1.8, 4.4] |
| GO: S below null band; S / null mean <= 0.8 | fail; fail | fail; fail |
| Both: damage matched; null mean >= 0.5 | pass; pass | pass; pass |
| PIVOT: S inside null band | pass | pass |
| PIVOT: injected S below null band | pass | **fail** |
| **Verdict** | PIVOT (noise) | ambiguous |

Neither primary meets the GO rule. **RTN meets the PIVOT criteria** as amended. Its S must fall below 0.537, a drop of 0.171 from the observed value, to leave the band; the injected control clears
that edge by only 0.044, from a single injection. **The GPTQ arm had no power in either direction at 25% removal:** both GO and a passed positive control needed S below 0.447, and the injected control
only reached 0.467. The comparator for GPTQ in the "dithered RTN" row is the pre-registered one; post hoc, pooled dithered GPTQ had S 0.683 against GPTQ's 0.684. **The joint verdict is ambiguous.**

**Table 3: disagreement positions**.

| Variant | keeps RL token | of changed, share moving to parent's token |
|---|---|---|
| RTN-3 | 0.547 [0.533, 0.561] | 0.500 [0.481, 0.519] |
| GPTQ-3 | 0.518 [0.509, 0.528] | 0.544 [0.531, 0.558] |
| Noise-3 | 0.518 [0.508, 0.528] | 0.513 [0.499, 0.527] |
| Dithered RTN-3 | 0.499 [0.491, 0.506] | 0.521 [0.510, 0.532] |
| Dithered GPTQ-3 | 0.506 [0.497, 0.516] | 0.531 [0.519, 0.543] |
| RTN-4 | 0.704 [0.692, 0.716] | 0.685 [0.666, 0.705] |
| GPTQ-4 | 0.695 [0.686, 0.704] | 0.687 [0.671, 0.703] |

**4 bits** is descriptive only: there was no dithered run and no null band, so no verdict. S was 0.951 (RTN), 0.921-0.933 (GPTQ, three draws) and 0.918-0.978 (weight noise, three seeds; pooled 0.943).
Similar S under weight noise means these figures are not evidence that rounding preserves anything in particular.

### 4.2 Weight level
These are CPU measurements, one run per pair, on which no rule rests. Intervals are bootstraps over matrices and cover neither pair-to-pair variation nor noise draws.

**Table 4.** 196 matrices per pair.


| Quantizer | P1 pi | P1 T | P4 pi | P4 T | C1 pi | C1 T |
|---|---|---|---|---|---|---|
| INT8 | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT4 | 1.011 [1.007, 1.016] | 1.012 [1.011, 1.013] | 1.014 [1.009, 1.019] | 0.992 [0.991, 0.994] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT3 | 1.023 [1.010, 1.035] | 1.022 [1.020, 1.023] | 1.025 [1.011, 1.038] | 1.011 [1.005, 1.017] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT2 | 1.009 [0.949, 1.056] | 1.025 [1.020, 1.030] | 1.047 [1.009, 1.082] | 0.655 [0.634, 0.676] | 0.996 [0.993, 1.000] | 0.980 [0.978, 0.981] |
| NVFP4 | 1.006 [0.992, 1.019] | 1.000 [0.988, 1.013] | 0.998 [0.994, 1.002] | 0.989 [0.986, 0.992] | 0.998 [0.997, 1.000] | 0.995 [0.995, 0.995] |

The pre-registered sign of erasure, pi clearly below 1, is not seen at any INT width or with NVFP4. This was a weak test: pi near 1 is what dithering predicts when the update is far below the step. It
does not show that behaviour survives. For P1 and P4 the cosine between Q(W_child) - W_parent and d is about 0.01 at INT4 (C1: about 0.87). Pooled values also hide cancellation: on P1 and P4, weights
with |W_parent| / step < 0.25 have T = 0 at INT4, INT3 and INT2, while the 0.25-0.5 bin is about 1.7-2.0 at INT4 and INT3. Under T, P4 keeps about two thirds at 2 bits. MXFP4 is omitted: its P1 value
is a storage artifact, and P4 was not checked for the same problem.

## 5. Limitations
**Deviations from the plan.**
- **The pre-registered follow-up for an ambiguous result (N = 128, run once, and the second pair P4 at output level) was not run.** N = 128 as coded does not fit one free Kaggle session (the N = 64
  run already took about 9.5 h against a 12 h limit), and no further GPU time was allocated. This is a deviation from the pre-registration. When it was dropped, the P1 output-level results above and
  the P4 weight-level results were known. The decision procedure is therefore unfinished.
- Raising N alone would not narrow a band driven by quantizer seeds. Adding GPTQ null seeds would also help, but would be a further deviation.
- Also planned and not run: a second set of 16 traces sampled from the parent, and GPTQ calibrated on RL traces. The plan's check on the tail-bin mass is not reported.

**Design.**
- One pair of 1.5B models at output level, no replication, and 64 traces from one sampling seed.
- **No accuracy test was run.** We measure neither accuracy nor length under free generation, nor behaviour.
- Traces come from the full-precision RL child, which may favour positions where it differs.
- S is a share of an output difference, and 1 - S is not all movement toward the parent (RTN: 1 - S = 0.29, rho = 0.14).

**Nulls and controls.**
- Meeting PIVOT does not exclude erasure. The control shows only that removing 25% of the weight update is detected, which is not removal of 25% of the output difference. There is one injection level
  and no dose-response, and no equivalence margin was set in advance.
- The RTN comparison is not tightly damage-matched: every dithered seed damaged the parent more than plain RTN (parent KL 0.125-0.146 against 0.118), though within the pre-set window. A tighter match
  could close part of the gap between 0.708 and 0.650; no such run was made. Weight noise is not matched on parent KL either (0.131).
- RTN's S lies inside the one-seed prediction band but above the t-interval of the dithered mean ([0.625, 0.676]). This is not an equivalence test.
- Seed spread exceeds trace intervals (sd 0.053 dithered RTN, 0.078 dithered GPTQ), so single runs or methods should not be compared using trace intervals. Trace intervals are not bootstrapped over
  seeds. GO compares against a 3-seed weight-noise mean, which is fragile given the per-seed spread in 4.1.
- The GPTQ band and positive control use calibration draw 0 only, while the GPTQ primary pools three draws, so calibration variance is missing from both.
- GPTQ is slightly above pooled weight noise in rho and flip-to-parent share. Its rho lies within the range of the three noise seeds, so this is not evidence of reversion.
- The 3-bit drop is not shown to be specific to rounding, since weight noise gives a similar S. Unbiased nulls also do not reproduce the structure of real rounding error [2611.22186].
- There is no output-level permuted or sign-shuffled update and no output-level SFT contrast, so nothing is shown to be special to RL.
- Flip-to-parent is confounded by margins: the parent's token may simply be the child's runner-up.

**Models and quantization.**
- Only block linear weights are quantized. Embeddings, norms, biases and the output head keep their updates, which puts a floor on S. Activations and KV cache are not quantized, and we make no speed
  claim.
- **The RL-vs-parent difference is confounded.** The P1 child is stored in float32 and the parent in bfloat16, so d includes precision differences. Their chat templates differ, and the parent is run
  on the child's prompts. S is therefore not a share of the RL update alone.
- P4's stored update is largely shaped by bfloat16 rounding (73% of its entries are exactly zero).
- C1 has a far larger median relative weight change (17%, against 0.12% for P1 and 0.11% for P4); it is not a replication or a matched RL-versus-SFT contrast.
- GPTQ is our own minimal implementation, checked against `gptqmodel` on synthetic layers only, and calibrated on WikiText-2. Calibration text can matter [2612.01177].

## 6. Conclusion
We offer a protocol for asking whether low-bit quantization removes a fine-tuning difference: quantize child and parent alike, compare output differences with unbiased null bands, check damage
matching, and require the test to detect an injected removal. On one pair at 3 bits, about 70% of the RL-vs-parent output difference was kept. RTN met the PIVOT (noise) criteria under an amended rule,
but GPTQ could not be decided, so the joint verdict is ambiguous. We do not conclude that there is no erasure, or that quantization only adds noise. One lesson from this case is that a null band built
from few seeds can be too wide to see the effect it is meant to test, and a positive control is what exposes this. A conclusive study needs more null seeds fixed in advance, several injection levels,
an equivalence margin, tighter damage matching, a second pair, and generation accuracy read against damage-matched noise.

## Broader Impact Statement
This work is a measurement protocol on two publicly released checkpoints. We do not foresee a direct risk of harm. The
main risk is misreading: the results should not be taken as evidence that quantization preserves the safety or
capability effects of fine-tuning, since no behaviour or accuracy was tested and the joint verdict is ambiguous.

## Appendix A: Method details
**Models and data.** Parent revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, child `e3f524ce413a296b4d388e7560dd5c82c1c56725`. Problems: `HuggingFaceH4/MATH-500` (test), indices shuffled with
Python `random.Random(0)`, first 64. Prompt: the problem plus " Let's think step by step and output the final answer within \boxed{}.", under the child's chat template. Sampling: top-k off, batch 8,
seed 0; EOS is kept as a scored position.

**Quantizers.** Only the 196 block linear weights (q, k, v, o, gate, up, down x 28 layers) are fake-quantized, at both weight and output level. INT-b is asymmetric min-max per output row and group of
128 input columns, with the range extended to include zero: s = (max - min) / (2^b - 1), z = round(-min / s), codes clipped to [0, 2^b - 1].
- *Weight noise:* W + u s, u uniform on [-1/2, 1/2], with s the RTN step of that model's group. Seeds 0, 1, 2.
- *Dithered RTN:* s (round(W/s + u) - u), same u distribution, no clipping. Seeds 0-18.
- For both, a seeded CPU generator is consumed matrix by matrix in module order, so parent and child get the same u.
- *GPTQ:* sequential block by block, group of 128, damping 0.01 of the mean Hessian diagonal, no activation ordering; scale and zero from the error-updated weights at the start of each group.
  Calibration: 64 windows of 1,024 tokens from `Salesforce/wikitext` (`wikitext-2-raw-v1`, train), window seeds 0, 1, 2. Parent and child each use their own inputs on the same windows.
- *Dithered GPTQ:* GPTQ with the rounding step replaced by the dithered one, clipped to the code range widened by one step each side. Dither seeds 0-4, calibration seed 0.
- *Injected removal:* child block weights set to W_parent + 0.75 (W_child - W_parent), then quantized as the primary; the parent side is unchanged.

**Measurement.** At each position the support is the full-precision child's top-256 token ids plus one tail bin, log(1 - their total mass), floored at -30; values are stored in fp16. Let pi_t be the
child's probabilities renormalised over these 257 bins, c_t(k) = l_t(k) - sum_j pi_t(j) l_t(j), and <a, b> = sum over positions and bins of pi a b, summed within a trace. Parent KL is KL(P || qP) on
the 257 bins (both renormalised), averaged over positions, then traces, then seeds. The damage ratio is primary over null. Pooled seeds or draws average the per-trace numerators and denominators.
Intervals are 95% trace bootstraps (10,000 resamples). "Keeps RL token" is one minus the share of disagreement positions where the argmax changed.

**Dithered-RTN per-seed S (seeds 0-18).** 0.650, 0.625, 0.683, 0.682, 0.642, 0.634, 0.656, 0.652, 0.604, 0.670, 0.515, 0.705, 0.679, 0.622, 0.570, 0.750, 0.686, 0.704, 0.625.

**Software and files.** Output-level run: Tesla T4, torch 2.11.0+cu130, transformers 5.20.2; other library versions and dataset revisions were not recorded. Main script `e1_reversion.py`, SHA-1 prefix
a75b2a4e4b39. Output-level numbers come from `config.json`, `function_summary.json` and `traces.jsonl` of the P1 run; weight-level numbers from the per-pair `weights_rows.jsonl`, with intervals by
bootstrap over matrices. Anonymised code and result link: **not yet available**.
