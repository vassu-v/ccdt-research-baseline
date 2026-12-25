# How Much of an RL Update Survives Low-Bit Quantization? A Null-Controlled Protocol and Its Limits

*Anonymous submission. Language-model assistance was used in this work.*

## Abstract
RL fine-tuning can change the weights of a reasoning model by amounts far smaller than a low-bit quantization step. We ask whether 3-bit post-training quantization removes
that change and moves the model back toward its pre-RL parent, or only adds noise. On the same reasoning traces we compare the RL model and its parent, each quantized the same
way, against unbiased null quantizers and a positive control with part of the update removed. On one pair of 1.5B models and 64 traces sampled from the RL model, the share S
of the RL-vs-parent output difference that was kept at 3 bits was 0.708 [0.692, 0.724] for round-to-nearest (RTN; null band [0.537, 0.764], 19 seeds) and 0.684 [0.660, 0.707]
for GPTQ (null band [0.447, 0.920], 5 seeds). The pull toward the parent, rho, was 0.139 [0.106, 0.171] and 0.190 [0.159, 0.218], against 0.168 [0.136, 0.198] for weight
noise. Our pre-registered test did not separate erasure from noise because one of its two primaries, GPTQ, could not have detected removal of 25% of the weight update. RTN
alone reads as noise. At 4 bits, descriptively, 92-95% of the difference was kept by RTN and GPTQ. All results concern next-token distributions under teacher forcing, not
accuracy or behaviour.

## 1. Introduction
RL fine-tuning is used to build reasoning models, and quantization is used to deploy them. RL updates are reported to be small and to sit on low-magnitude weights [2505.11711,
2507.17107, 2511.08567], and low-bit quantization is reported to bring back unlearned knowledge [2410.16454]. This raises the question of whether quantization undoes RL.

There is also reason for doubt. Unbiased (dithered) rounding keeps a small update in expectation [2611.38614]. A quantized model that does worse, or looks more like its
parent, therefore does not by itself show reversion. Noise alone can raise entropy [2510.11696] and can shrink the measured output difference; the direction of entropy effects
is not settled, since MXFP4 RTN is also reported to lower entropy at high-entropy forks [2612.33476].

We therefore ask: relative to an unbiased quantizer doing comparable damage, is the RL update lost more? We contribute:

- an output-space measurement for an RL-tuned reasoning model, with the parent quantized the same way;
- decision rules with unbiased null bands, a damage-match check and an injected-erasure positive control, which was detected for RTN but not for GPTQ;
- measurements on one model pair, including which argmax token is chosen where the RL model and parent disagree.

The joint verdict is **ambiguous**. This is not a finding that nothing is lost. We propose no new quantization method, and we make no claim that any effect is, or is not,
specific to RL.

## 2. Related work
Our reading depth varied across these papers (full, partial or abstract only). We found no paper doing exactly this comparison for RL-tuned reasoning models in a logged
search, which is not exhaustive.

**Quantized reasoning models.** Low-bit damage is reported to depend on bit width and model size, often with longer outputs [2504.04823, 2505.11574, 2606.25519, 2612.11997],
to concentrate on hesitation or branch positions [2606.00206], and calibration data affects output length [2612.01177]. We add the pre-RL parent as a second reference.

**RL, then quantization.** Part of a GRPO reward gain is reported lost after quantization [2511.15694]; we found no quantized parent or weight-change analysis in what we read.
A length-control RL model has been quantized [2509.18382]. Quantization loss has been compared for an RL and a distilled model said to share a base, on accuracy [2504.04823],
so an RL-versus-SFT contrast is not wholly new.

**Does quantization undo fine-tuning?** The question and design have precedents, and we do not claim them. Whether 3-bit quantization partly undoes instruction tuning has been
tested with matched base builds, and rejected as a general account [2608.06564]. A style-score drop under FP8 has been read as movement toward the base [2603.22324]. Original
and edited (abliterated) models have both been quantized and compared against noise floors [2612.06673]. A study with quantized base and fine-tuned models and a size-matched
noise control reports that the weight update is almost entirely kept in direction while behaviour still shifts [2611.00665]. Loss of small updates is studied for unlearning
[2410.16454, 2605.15138, 2602.13151, 2605.02196].

**Why small updates may survive or vanish.** The dither argument is not ours: it appears as a lemma in [2611.38614], under a modelling assumption that the rounding phase is
uniform and independent of the update. That work also shows a failure case, where updates on near-zero weights fall into one quantization cell. Shuffled or Gaussian copies of
a quantization error do not reproduce the real error's effect [2611.22186], which limits what an unbiased null can show. Random weight changes also alter outputs mostly where
the base is uncertain [2612.00364], so matched nulls are needed.

**Baselines.** Our GPTQ is a minimal implementation of [2210.17323], calibrated on WikiText-2, not the paper's setup. Quantizers that use the fine-tuning change already exist
[2602.02581, 2603.22324, 2511.07842].

## 3. Method

### 3.1 Models and traces
The main pair, P1, is the parent `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` and its RL child `agentica-org/DeepScaleR-1.5B-Preview`. We sample one trace for each of 64
MATH-500 problems from the full-precision child (its chat template, temperature 0.6, top-p 0.95, top-k off, up to 4,096 tokens). Every variant is teacher-forced on these
tokens in float32. There are 163,001 positions, of which 11,164 are argmax disagreements between RL model and parent; 17 traces hit the length cap. Distributions are stored on
the child's top-256 tokens plus a tail bin.

### 3.2 Quantities
Let c be log-probabilities centred under the RL child's distribution, R and P the full-precision child and parent, and qR and qP their quantized versions.

- **S** = <c_qR - c_qP, c_R - c_P> / ||c_R - c_P||^2. A value of 1 means the difference is kept.
- **rho** = <c_qR - c_R, c_P - c_R> / ||c_P - c_R||^2. A value of 0 means no pull toward the parent.
- **Flip-to-parent share:** among disagreement positions where quantization changed the argmax, the share that moved to the parent's token.

Each is a ratio of sums per trace, then a mean over traces, with a 95% trace bootstrap (10,000 resamples). Noise alone predicts S < 1 and rho > 0, so both are read against
nulls, not against 1 or 0.

### 3.3 Variants and controls
| Variant | Seeds or draws | Role |
|---|---|---|
| RTN, 3-bit | deterministic | primary |
| GPTQ, 3-bit (WikiText-2, 64 x 1,024 tokens) | 3 calibration draws; verdict uses draw 0 | primary |
| RTN and GPTQ, 4-bit | as above | secondary, no null band |
| Uniform weight noise with RTN's error variance, 3- and 4-bit | 3 | noise control |
| Dithered RTN, 3-bit | 19 | null band for RTN |
| Dithered GPTQ, 3-bit, calibration draw 0 | 5 | null band for GPTQ |
| 3-bit RTN and GPTQ on a child with 25% of the update removed | as primaries | positive control |
| INT8 RTN; second full-precision pass | - | sanity |

A null band is mean +/- t(0.975, K-1) * sd * sqrt(1 + 1/K) over the K seeds' S. Weight noise and dithered RTN have the same error distribution for one model, so passing both
is not two independent tests.

### 3.4 Pre-registered decision rules
The rules were fixed in our experiment plan before any function-level result of the full run.

- **Sanity gate:** INT8 S >= 0.95 and |rho| <= 0.02; second pass |S - 1| and |rho| <= 0.001; the run-precision update has cosine >= 0.99 with the stored update.
- **GO (erasure), per primary, all of:** S <= 0.8 with its interval excluding 1; rho at least 0.05 above weight noise (paired interval excluding 0); S below weight noise and
  below dithered RTN (paired); flip-to-parent share at least 10 points above noise; S below the null band; S / null mean <= 0.8; parent KL, primary over null, within 0.8-1.25;
  null mean S >= 0.5.
- **GO overall:** one primary meets all, the other's S is not above its null mean, and every condition then holds on a second pair.
- **PIVOT (noise), on both primaries:** S inside the null band, damage matched, null mean S >= 0.5, and the positive control below the band.
- **Ambiguous:** anything else. The number of traces then goes to 128 (run once) and a second pair is added.

The plan was amended before the full run: rules were tightened three times, the PIVOT rule was loosened once by decision of the project owner, precision moved to float32 after
a smoke run failed a sanity check, and further additions set a report-only arm and the replication pair.

### 3.5 Weight-level check
For d = W_child - W_parent on 196 block linear matrices (group size 128) we compute pi = <Q(W_child) - W_parent, d> / ||d||^2 (pre-registered) and T = <Q(W_child) -
Q(W_parent), d> / ||d||^2 (exploratory). This was run on P1, on a second RL pair P4 (`Qwen/Qwen2.5-Math-1.5B` to `sail/Qwen2.5-Math-1.5B-Oat-Zero`) and on an SFT contrast C1
(the same parent to the P1 parent).

## 4. Results

### 4.1 Output level, P1
The sanity gate passed (INT8 S 0.999, rho -0.0002; second pass S 1.000, rho 0.000; update cosine 1.0). Brackets are trace bootstraps and do not include the quantizer's random
draw.

**Table 1.**

| Variant | S | rho | parent KL | S / null mean | null band (K) | KL ratio to null | injected S |
|---|---|---|---|---|---|---|---|
| RTN-3 | 0.708 [0.692, 0.724] | 0.139 [0.106, 0.171] | 0.118 | 1.09 | [0.537, 0.764] (19) | 0.88 | 0.493, below band |
| GPTQ-3 | 0.684 [0.660, 0.707] | 0.190 [0.159, 0.218] | 0.120 | 1.00 | [0.447, 0.920] (5) | 0.92 | 0.467, **inside** |
| Noise-3 | 0.665 [0.646, 0.684] | 0.168 [0.136, 0.198] | 0.131 | - | - | - | - |
| RTN-4 | 0.951 [0.941, 0.960] | -0.006 [-0.019, 0.007] | 0.020 | - | none | - | - |
| GPTQ-4 | 0.926 [0.918, 0.935] | 0.041 [0.030, 0.052] | 0.022 | - | none | - | - |
| Noise-4 | 0.943 [0.936, 0.949] | - | - | - | none | - | - |

The 19 dithered RTN seeds gave mean S 0.650 (sd 0.053, range 0.515-0.750, pooled rho 0.210). The 5 dithered GPTQ seeds gave 0.713, 0.690, 0.790, 0.643 and 0.582 (mean 0.683,
pooled rho 0.183). The other two GPTQ calibration draws gave 3-bit S of 0.749 and 0.652.

**Table 2: decision conditions** (differences are primary minus control).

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

Neither primary meets the GO rule. RTN meets every PIVOT condition. GPTQ cannot be decided: its band, from 5 seeds, is too wide for the injected erasure to fall below it.
**The joint verdict is ambiguous.**

**Table 3: disagreement positions.**

| Variant | keeps RL token | of changed, share moving to parent's token |
|---|---|---|
| RTN-3 | 0.547 [0.533, 0.561] | 0.500 [0.481, 0.519] |
| GPTQ-3 | 0.518 [0.509, 0.528] | 0.544 [0.531, 0.558] |
| Noise-3 | 0.518 [0.508, 0.528] | 0.513 [0.499, 0.527] |
| Dithered RTN-3 | 0.499 [0.491, 0.506] | 0.521 [0.510, 0.532] |
| Dithered GPTQ-3 | 0.506 [0.497, 0.516] | 0.531 [0.519, 0.543] |
| RTN-4 | 0.704 [0.692, 0.716] | 0.685 [0.666, 0.705] |
| GPTQ-4 | 0.695 [0.686, 0.704] | 0.687 [0.671, 0.703] |

**4 bits** is descriptive only: there was no dithered run and no null band, so no verdict. S was 0.951 (RTN), 0.924-0.933 (GPTQ, three draws) and 0.918-0.978 (weight noise,
three seeds).

### 4.2 Weight level
These are CPU measurements, one run per pair, on which no rule rests. Intervals are bootstraps over matrices and cover neither pair-to-pair variation nor noise draws.

**Table 4.**

| Quantizer | P1 pi | P1 T | P4 pi | P4 T | C1 pi | C1 T |
|---|---|---|---|---|---|---|
| INT8 | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT4 | 1.011 [1.007, 1.016] | 1.012 [1.011, 1.013] | 1.014 [1.009, 1.019] | 0.992 [0.991, 0.994] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT3 | 1.023 [1.010, 1.035] | 1.022 [1.020, 1.023] | 1.025 [1.011, 1.038] | 1.011 [1.005, 1.017] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| INT2 | 1.009 [0.949, 1.056] | 1.025 [1.020, 1.030] | 1.047 [1.009, 1.082] | 0.655 [0.634, 0.676] | 0.996 [0.993, 1.000] | 0.980 [0.978, 0.981] |
| NVFP4 | 1.006 [0.992, 1.019] | 1.000 [0.988, 1.013] | 0.998 [0.994, 1.002] | 0.989 [0.986, 0.992] | 0.998 [0.997, 1.000] | 0.995 [0.995, 0.995] |

The pre-registered sign of erasure, pi clearly below 1, is not seen at any INT width or with NVFP4. This was a weak test: pi near 1 is what dithering predicts when the update
is far below the step. It does not show that behaviour survives. For P1 and P4 the cosine between Q(W_child) - W_parent and d is about 0.01 at INT4 (C1: about 0.87). Pooled
values also hide cancellation: on P1 and P4, weights with |W_parent| / step < 0.25 have T = 0 at INT4, INT3 and INT2, while the 0.25-0.5 bin is about 1.7-2.0 at INT4 and INT3.
Under T, P4 keeps about two thirds at 2 bits. MXFP4 is omitted: its P1 value is a storage artifact, and P4 was not checked for the same problem.

## 5. Limitations
**Design and follow-up.**
- One pair of 1.5B models at output level, no replication, and 64 traces from one sampling seed.
- The pre-registered follow-up for an ambiguous result (N = 128, run once, plus the second pair P4) **was not run**.
- **No accuracy test was run.** We measure neither accuracy nor length under free generation, nor behaviour.
- Traces come from the full-precision RL child, which may favour positions where it differs.
- S is a share of an output difference, and 1 - S is not all movement toward the parent (RTN: 1 - S = 0.29, rho = 0.14).

**Nulls and controls.**
- The RTN noise reading does not exclude small erasure. The control shows only that removing 25% of the weight update is detected, which is not removal of 25% of the output
  difference.
- The RTN comparison is not tightly damage-matched: every dithered seed damaged the parent more than plain RTN (parent KL 0.125-0.146 against 0.118), though within the pre-set
  window. A tighter match could close part of the gap between 0.708 and 0.650; no such run was made.
- RTN's S lies inside the one-seed prediction band but above the t-interval of the dithered mean ([0.625, 0.676]). No non-inferiority margin was set, so this is not an
  equivalence test.
- Seed spread exceeds trace intervals (sd 0.053 dithered RTN, 0.078 dithered GPTQ), so single runs or methods should not be compared using trace intervals.
- The GPTQ band uses one calibration draw and omits calibration variance.
- GPTQ is slightly above weight noise in rho and flip-to-parent share. Weight noise is not shaped like GPTQ's error and the intervals omit seed spread, so this is not evidence
  of reversion.
- The 3-bit drop is not shown to be specific to rounding, since weight noise gives a similar S. Unbiased nulls also do not reproduce the structure of real rounding error
  [2611.22186].
- With no function-level permuted-update control, nothing is shown to be special to RL.
- Flip-to-parent is confounded by margins: the parent's token may simply be the child's runner-up.

**Models and quantization.**
- Only block linear weights are quantized. Embeddings, norms, biases and the output head keep their updates, which puts a floor on S. Activations and KV cache are not
  quantized, and we make no speed claim.
- The P1 child is stored in float32 and the parent in bfloat16, so d includes precision differences. Their chat templates differ, and the parent is run on the child's prompts.
- P4's stored update is largely shaped by bfloat16 rounding (73% of its entries are exactly zero).
- C1 has a far larger median relative weight change (17%, against 0.12% for P1 and 0.11% for P4); it is not a replication or a matched RL-versus-SFT contrast.
- GPTQ is our own minimal implementation, checked against `gptqmodel` on synthetic layers only, and calibrated on WikiText-2. Calibration text can matter [2612.01177].

## 6. Conclusion
We offer a protocol for asking whether low-bit quantization removes an RL update: quantize child and parent alike, compare output differences with unbiased null bands, check
damage matching, and require the test to detect an injected erasure. On one pair at 3 bits, about 70% of the RL-vs-parent output difference was kept. RTN read as noise, but
GPTQ could not be decided, so the joint verdict is ambiguous. We do not conclude that there is no erasure, or that quantization only adds noise. The protocol's main practical
lesson from this run is that a null band built from few seeds can be too wide to see the effect it is meant to test, and a positive control is what exposes this. A conclusive
study needs adequate null seeds fixed in advance, tighter damage matching, a second pair, and generation accuracy read against damage-matched noise.
