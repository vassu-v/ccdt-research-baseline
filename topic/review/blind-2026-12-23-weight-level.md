# Blind review: weight-level pi (read only method.md and pair_1..3.json)

## Verdict
The narrow statement holds: in pairs 1 and 2, the component of Q(B)-Q(A) along d is about d on average.
"Quantization does not erase the weight change" is much stronger than that, and the draft has errors.

## Draft, clause by clause
- "Across all three pairs ... at or slightly above 1 at every integer bit width": not exact.
  Pairs 1 and 2 pass (1.0002 to 1.047). Pair 3 is below 1: int2 0.996, int3 0.99997, int4 0.99995.
  Say "within 0.005 of 1 or above it (0.996 to 1.047)".
- "integer" silently drops MXFP4/NVFP4: pair 1 MXFP4 is 1.59 (not "slightly above"); pair 2 NVFP4 0.998;
  pair 3 MXFP4 0.992, NVFP4 0.998. State the scope and report these.
- "quantization does not erase the weight change": not supported as worded (see below).
- "kept about as much as ... permuted within rows": loose. real minus perm:
  pair 1 int2/3/4 = -0.019/-0.003/-0.003; pair 2 = +0.094/+0.019/+0.010; pair 3 int2 = +0.018.
  Pair 2 MXFP4 is 1.001 real vs 1.249 perm, a clear counterexample if the sentence covers all formats.
  No interval or equivalence margin is given for the difference.

## What the numbers do not support
- Preservation of the change. cos(Q(B)-Q(A), d) is tiny in pairs 1 and 2. Since |D|/|d| = pi/cos, the
  quantized difference is about 410-480x larger than d at int2, 84-98x at int4, 5-6x at int8.
  The signal is there in projection but buried in much larger, nearly orthogonal rounding change.
  Only pair 3 keeps the difference recognisably (cos 0.85 at int4, 0.999 at int8; int2 only 0.31).
- Anything about behaviour, logits or evals. This is weight space only.
- Anything special about fine-tuning. noise_pi is also near 1 (0.988 to 1.030).
- "Slightly above 1" as an effect. 4-bit bootstrap intervals exclude 1 for pairs 1 and 2, but the noise
  control itself moves by up to 3% (pair 2: int2 1.030, int3 0.992), with one draw and no seeds.
  Intervals exist only for int4, only over matrices.

## Artifacts and confounds
1. Expected from rounding alone. When |d| is far below the step (frac_substep 1.0, mask_rate >0.99 at
   int2-4 in pairs 1, 2), a weight flips with probability about |d|/step and jumps one step, so the mean is d
   if base weights sit uniformly in their cells. dither_T is 0.998 to 1.003, consistent with this.
2. The average hides opposite behaviour. In the Tw0 bins (undefined in method.md; apparently |w0|/step),
   int2-4 give exactly 0 for 0-0.25 and about 1.7-2.0 for 0.25-0.5 in pairs 1 and 2 (pair 2 int2: 0.57).
   So some weights lose the change entirely (36% of d energy at int2, 7-9% at int4 in pairs 1, 2) while
   others have it doubled. pi near 1 is partly cancellation.
3. pi and T disagree. sum(Tw0*dsq) reproduces T, not pi. Pair 2 int2: T = 0.655, pi = 1.047.
   Smaller gaps: pair 2 int4 0.992 vs 1.014; pair 1 int2 1.025 vs 1.009. method.md does not define T.
   If T is the same quantity under another pooling or weight subset, the headline depends on that choice.
4. dtype. Pair 1 compares bf16 A with fp32 B, so d includes precision differences, not only training.
   In pair 2, 73% of d is exactly zero (bf16 grid or frozen weights, cannot tell which).
   Permuting within rows then moves changes onto weights with other magnitudes and ULPs; A + perm(d) may
   not be bf16-representable. Whether it was re-cast is not stated. perm_mask_rate differs in pair 2.
5. Pooling. A pooled ratio is dominated by the matrices with the largest |d|^2. No per-matrix spread shown.
6. Pair 3 is a different regime (much larger change, mask_rate 0.93 down to 0.06), so it is not a third
   replication of the same finding. Its tied/untied embedding mismatch should be confirmed not to enter the
   196 matrices. Its interval [1.000,1.000] is rounding, not certainty.
7. Scope: three pairs, one size, CPU, one run each.

## The one extra analysis
Reconcile pi with T: recompute both per matrix from the same tensors, with identical dtypes (A, B, A+perm(d)
all on one grid), and report the pooled value, the median and spread over matrices, and which weights each
includes. If pair 2 int2 is really 0.655, the first clause is false. If pi is right and T has a documented,
different definition, confidence in "mean transmission is about 1" rises a lot.
(Next in line: an eval of B-minus-A behaviour after quantization, needed for any "not erased" claim.)

## Suggested wording
"In weight space, the pooled projection of Q(B)-Q(A) onto B-A is close to 1 for integer rounding
(0.996 to 1.047), as it is for matched noise; in two of three pairs this projected component is a very
small part of a much larger quantized difference. It does not show that the fine-tuned behaviour survives."

## What we changed (orchestrator)
- The packet misdefined `pi`: in the code it is `<Q(B) - A, d>/|d|^2` (against the unquantized base). The measure the
  reviewer was told about, `<Q(B) - Q(A), d>/|d|^2`, is the field `T`. So the pi/T gap is two different measures.
- T values are now reported in `FINDINGS.md`; on pair 2 (P4) at INT2, T = 0.655, so "no erasure" does not hold under
  that measure there. The draft sentence is not used.
