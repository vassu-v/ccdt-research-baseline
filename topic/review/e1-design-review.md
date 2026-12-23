# E1 design review (hostile, pre-function-level data)

Date: 2026-12-23. Reviewed: `topic/EXPERIMENTS.md` (with 1.7) and `scripts/e1_reversion.py` at 77eeaa6.

**What data had been seen.** No function-level result on a real model exists. Real weight-level results for P1 were
committed partway through this review (d6250ad, FINDINGS.md). I saw them after the derivations and after building
the toy pair, before writing the rules below. No threshold here is set from them.

**Evidence base.** Algebra plus **simulations on a toy pair**. No 1.5B weights, no GPU. No paper was opened for
this review, so none is cited.

## Bottom line

As written, a function-level run is unlikely to give a trustworthy answer either way. PIVOT cannot fire, the
intervals omit the noise from the quantizer's own random draw, and GO turns on a very noisy flip condition and on
how much the primary damages the model compared with the controls.

## The noise model

Per position, pi = FP child distribution, c_x = log p_x centred under pi, D = c_R - c_P, `[a,b]` = pi-weighted
inner product summed over a trace, qR/qP = quantized child/parent.

**Exact identity (no assumptions):** `S = 1 - rho - k_P`, where `k_P = [c_qP - c_P, D]/[D,D]` is the quantized
parent's drift along the RL direction. S and rho are one measurement plus that drift, not two.

**Model:** `c_qR = b (c_R - lam D) + e_R`, `c_qP = b c_P + e_P`. b <= 1 is the share of log-prob signal kept,
lam the share of the RL update erased (in output space), e zero-mean over quantizer draws. b < 1 even for unbiased
weight noise: RMSNorm renormalises the noisy hidden state, which shrinks the signal part (roughly 1/sqrt(1+nsr)),
a temperature rise. Then

- `E[S] = b (1 - lam)`
- `E[rho] = kappa (1 - b) + b lam`, with `kappa = [c_R, D]/[D,D]`
- `d_rho = rho_primary - rho_null = kappa (b_null - b_primary) + b_primary * lam`

kappa >= 0 whenever the parent's log-probs are no more spread out than the child's, and it is large if RL mainly
sharpens (`c_P = a c_R` gives `kappa = 1/(1-a)`). So **pure noise predicts S = b < 1 and rho = kappa (1 - S)**,
not S = 1 and rho = 0. The table in section 0 and "reversion coefficient is about 0" in FINDINGS.md are wrong on
this.

## Simulation setup

2-layer, 64-wide Qwen2. Parent: supervised on a noisy 6-step running sum (systematic error on adding 7, hesitation
token). Child: policy gradient on the block linears only; accuracy 0.42 to 1.00. Relative weight change 5.9%
(committed P1 median: 0.12%, so the toy's update is far larger). 1,024 sampled traces grouped into 64. Quantizer
group 32. Bit width 2 gives meaningful damage (null S 0.84-0.93). kappa = 1.25; on this pair rho of the two
unbiased nulls (0.17, 0.09) is close to `kappa (1 - S)` (0.20, 0.09). The repo's `variant_summary`/`kill_go_readout`
from 77eeaa6 produce the decisions. **Magnitudes will not transfer to 1.5B; the identity, the algebra and the
missing variance term do.**

Truth is known because the primary is an unbiased quantizer (random-offset RTN, or GPTQ with the same dither) and
"erasure" is injected by shrinking the child's weight update before quantizing. 20 seeds per row:

| Injected erasure (weights) | Primary | Coded GO | Coded PIVOT | GO if flip condition removed | Null-band test (T1) says erased | Inside null band |
|---|---|---|---|---|---|---|
| none | dither | 0 | 0 | 1 | 0 | 19 |
| none | GPTQ-dither | 0 | 0 | 0 | 0 | 19 |
| 25% | dither | 7 | 0 | 20 | 19 | 0 |
| 25% | GPTQ-dither | 18 | 0 | 20 | 17 | 0 |
| 50% | dither | 16 | 0 | 20 | 20 | 0 |
| 50% | GPTQ-dither | 20 | 0 | 20 | 20 | 0 |
| none, but 1.5x the noise amplitude of the controls | dither | 1 | - | **17** | - | - |

Removing 25% / 50% of the weight update lowered S by about 30% / 60% relative to the null: lam in weight space is
not lam in output space.

## Findings, ranked

| # | Severity | Finding | Fix | Effect on pre-registration |
|---|---|---|---|---|
| 1 | Critical | Intervals omit quantizer-draw variance | T1 | tighten |
| 2 | Critical | Controls are not damage-matched nulls, above all for GPTQ | T2, L3 | tighten; L3 loosens |
| 3 | Critical | PIVOT cannot be reached | L1 | loosen |
| 4 | High | The flip condition decides outcomes and is mostly noise | L2 | loosen (only after T1, T2) |
| 5 | High | S <= 0.8 can be met by damage alone | T4 | tighten |
| 6 | High | No demonstration that the test can see erasure | T3 | tighten |
| 7 | Medium | Procedure gaps: two primaries, replication, saturation, escalation | T5 | tighten |
| 8 | Medium | Part of the RL update is never quantized; GPTQ noise is not shared | R1 | report only |
| 9 | Low | Sanity gate and confounds | T6 | tighten |

### 1. No interval includes the quantizer's draw (Critical)

The bootstrap resamples traces. One quantized model is one draw of rounding errors, shared by every trace.

- Simulation: seed-to-seed SD of S 0.056-0.065 against a median CI half-width of 0.013-0.016; rho 0.049-0.075
  against 0.011-0.019. The flip-share difference has SD 0.25-0.28, against a threshold of 0.10.
- The code review (`e1-code-review.md`, finding 2) reproduced this on another toy: CIs excluded 0 for a
  pure-noise "primary" in 78-79% of draws.
- Consequences: "CI excluding 0 / 1" is close to meaningless; more traces shrink the wrong term, so "Ambiguous,
  raise N to 128" makes false separations *more* likely; the power calculation in 1.4 does not apply. The smallest
  detectable drop in S is about 2 seed-SDs however many traces are used (toy: 0.12-0.14).

### 2. The controls are the wrong nulls (Critical)

- `noise_w3` and `dither_w3` add independent error on RTN's grid. GPTQ shapes its error to spare the outputs.
  Simulation, W2: GPTQ moves the child by KL 0.036, noise by 0.19, dither by 0.26.
- By the d_rho formula, a null that damages more than the primary pushes d_rho negative. Erasure-free GPTQ gives
  d_rho = -0.11: outside the 0.03 PIVOT margin and the wrong sign for GO, so GPTQ needs far more erasure to pass.
  The gap grows with kappa and with the damage gap.
- The reverse case is a false-GO path: an unbiased primary that damages more than the controls passes every GO
  condition except the flip one in 17 of 20 seeds (last table row). `damage_matched` is only reported, and uses
  child NLL.
- **Noise and dither are the same null.** Each model's per-weight error is U(-s/2, s/2), independent across
  weights, under both; rho and flips depend on the child alone and S is linear in the two models. So their
  expectations are equal and only the variance differs (toy means of S over 20 seeds: 0.82 and 0.83). A1's toy gap
  (0.68 vs 0.80) is draw noise; "below both" tests one null twice.

### 3. PIVOT is unreachable (Critical)

PIVOT needs the CI of S to include 1, but pure noise gives S = b < 1 (noise model above). Coded PIVOT fired in
0 of 40 erasure-free seeds. A true H-noise outcome will be called Ambiguous.

### 4. The flip condition (High)

- With 25% erasure and dithered RTN, S is far below the null and every other GO condition passes in 20 of 20
  seeds; the flip condition passes in 7, so GO fires 7 times in 20.
- It is also what blocks the false GO of finding 2 today. **Removing it without damage matching would be unsafe.**

### 5. S <= 0.8 does not measure erasure (High)

Any quantizer with b <= 0.8 meets it. Divide by the null: `S / mean(S_null)` estimates `1 - lam` at matched damage.
Since the null's S is below 1, requiring the ratio to be <= 0.8 is stricter than the present bar.

### 6. No positive control (High)

Nothing shows that the run could detect erasure at W3 on this pair. An injected-erasure child costs one extra
quantize-and-record pass per primary.

### 7. Procedure gaps (Medium)

Two primaries with no rule for disagreement; "replicate" has no pass rule; escalating after an Ambiguous result is
optional stopping; at heavy damage S tends to 0 for any quantizer and no rule declares the width saturated.

### 8. Two things to report (Medium)

- Only the block linears are quantized. Embeddings, norms, biases and the output head keep their RL update in both
  quantized models, so S has a floor and erasure is diluted. From reading the code; not simulated.
- "Shared quantization noise cancels" (1.3) is weak for GPTQ: correlation of child and parent weight errors was
  0.24-0.32 for GPTQ and 0.64-0.84 for RTN on the toy.

### 9. Sanity gate and confounds (Low)

- `KL(RL||RL) = 0` compares a record with itself, and is not coded. The INT8 gate passed in the toy (S 0.9995,
  rho 0.001); it checks plumbing, not behaviour at W3.
- fp16 rounds the fp32 child but not the bf16 parent. Synthetic weights: cosine between the fp16 delta and the true
  delta is 0.85 at relative size 3e-4, 0.98 at 1e-3, 0.998 at 3e-3. P1's committed median (1.2e-3) is in the
  tolerable range, but check it.
- Traces come from the FP child. Primary and null share positions, so the contrast is fair, but claims hold only
  for child-generated contexts. The 16 parent traces promised in section 4 are not coded.
- Plan 1.4 asks for 3 GPTQ calibration seeds; the config default is still 1.

## Proposed wording

### A. Tightening (conditions added on top of 1.5; adoptable now)

> **T1. Null band.** For each primary run null quantizers on the same traces: for RTN-W3, `dither_w3` with K = 19
> seeds; for GPTQ-W3, GPTQ with subtractive dither with K >= 5 seeds (same calibration and damping;
> `q = (clamp(round(w/s + u) + z, -1, qmax+1) - z - u) * s`, u ~ U(-1/2, 1/2), same u for child and parent).
> Band = mean +/- t(0.975, K-1) * sd * sqrt(1 + 1/K) of the null seeds' S. GO additionally requires the primary's S
> below the band. Report every seed's S and rho.

> **T2. Damage match.** Before reading S or rho, compare mean KL(FP parent || quantized parent) of the primary and
> of its T1 null (the parent carries no RL update, so erasure cannot move it). If the ratio is outside 0.8-1.25,
> rescale the null's dither amplitude until it is inside. No GO or PIVOT is read from an unmatched pair.
> (The limits are a judgement call.)

> **T3. Positive control.** For each primary also quantize `W_P + 0.75 (W_RL - W_P)` (block linears) with the same
> quantizer and score it like the primary. PIVOT is allowed only if its S falls below the null band.

> **T4. Damage-normalised survival.** GO additionally requires `S / mean(S_null) <= 0.8`.

> **T5. Procedure.** GO needs one primary to meet every GO condition and the other's S not above its null mean.
> "Replicate" means every GO condition on P4 or P2 with unchanged settings; a failed replication is no GO. A width
> whose null has mean S < 0.5 is saturated and gives neither GO nor PIVOT. The N = 128 run is made once, is final,
> and does not count as answering finding 1.

> **T6. Sanity.** Record a second, independent FP pass of both models as a variant: require |S - 1| <= 0.001 and
> |rho| <= 0.001. Require cos(fp16(W_RL) - fp16(W_P), W_RL - W_P) >= 0.99 over the block linears, else record the
> FP references in fp32.

Cost, from the plan's own runtime estimates in 1.6 (not measured): K = 19 dither seeds on both models at 1-3 min a
pass is about 40-115 min; K = 5 GPTQ-dither seeds about 60-130 min. Budget a second Kaggle session.

**T1 alone does not fix missed detections:** as an added condition it can only remove GOs.

### B. Loosening (needs Shorya's decision, before any function-level run)

> **L1. PIVOT** (replaces "S's CI includes 1 and rho within +/-0.03 of the noise control"): on both primaries, S
> inside the T1 band, T2 satisfied, and the T3 positive control below the band. Simulation: inside the band in 38 of
> 40 erasure-free seeds and 0 of 80 erased ones. A wide band makes "inside" easy, which is why T3 is required.

> **L2. Flip condition:** remove it from GO; report the flip-to-parent share and its difference from the null as
> secondary. **Adopt only together with T1 and T2.**

> **L3. GPTQ controls:** for GPTQ-W3, replace the comparisons with `noise_w3` and `dither_w3` in 1.5 and A1 by the
> GPTQ-dither null of T1.

If only one loosening is accepted, take L1: without it one of the two answers cannot occur. L2 is next.

### C. Report-only (R1) and corrections

- Report kappa (computable from the two FP records alone), the parent KL per variant, and the child-parent error
  correlation.
- Report the share of D carried by unquantized parameters: score the child with the parent's block linears
  swapped in (one extra pass), `u = [c_hybrid - c_P, D]/[D,D]`. If u is large, S cannot fall below about u * b.
- Any "damage concentrates at forks" claim needs the same null per entropy decile, since noise also varies with
  entropy.
- Correct the noise predictions in section 0 and FINDINGS.md to `S = b < 1`, `rho = kappa (1 - S)`.

## Fixed while this review was under way (77eeaa6), not open

Per-trace ratios now match plan 1.3; GPTQ seed 0 is no longer dropped from pooling; an uncomputable flip condition
now fails instead of passing.

## Limits

One toy pair, one bit width for the decision table, 20 seeds per row (rates are rough). The null-band test was
scored on S alone, not as a full conjunction with 1.5. Seed variance on a 1.5B model is unmeasured and may be
smaller; T1 measures it instead of assuming it.
