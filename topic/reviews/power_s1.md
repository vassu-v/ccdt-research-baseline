# Power note for S1's gap gates (2026-12-23)
Written before S1 results were used. Computed, not measured. No threshold in `topic/S1_DECISIONS.md` is changed.

## Assumptions
- The problem is the unit; problems are independent draws from a larger pool. One sample per problem and arm, so
  generation randomness is part of the per-problem noise.
- Each paired difference is -1, 0 or +1. `q` is the discordance rate (problems where the two arms differ in
  correctness), `D` the true gap, so `q >= |D|`. `q` is unknown until S1; 0.2-0.5 is taken as plausible for a
  15-30 point gap (independent arms at 20% and 50% accuracy would give 0.5; correlation lowers it).
- Half-width: `1.96 * sqrt((q - D^2) / n)`. A check against `e1_lib.paired_bootstrap` (mean of 20 synthetic data
  sets, 10k resamples) agrees to within 0.05 points.
- Gate probabilities are exact (trinomial) for "observed gap >= threshold", the rule `analyse()` applies.

## 95% half-width of a paired difference (points)
| q | D=0, n=200 | D=0, n=500 | D=15, n=200 | D=15, n=500 | D=30, n=200 | D=30, n=500 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 4.4 | 2.8 | - | - | - | - |
| 0.2 | 6.2 | 3.9 | 5.8 | 3.7 | - | - |
| 0.3 | 7.6 | 4.8 | 7.3 | 4.6 | 6.4 | 4.0 |
| 0.4 | 8.8 | 5.5 | 8.5 | 5.4 | 7.7 | 4.9 |
| 0.5 | 9.8 | 6.2 | 9.6 | 6.1 | 8.9 | 5.6 |

## Gate errors
"Pass" means observed gap >= threshold. Below the threshold the entry is the false-pass probability; at or above it,
the false-stop probability (1 - pass). S1 runs at n=200; n=500 is shown for comparison.

15-point gate (below it: no GPU).

| True gap | Error | q=0.2, n=200 / 500 | q=0.35, n=200 / 500 | q=0.5, n=200 / 500 |
| --- | --- | --- | --- | --- |
| 5 | false pass | 0.001 / 0.000 | 0.010 / 0.000 | 0.025 / 0.001 |
| 10 | false pass | 0.06 / 0.006 | 0.13 / 0.03 | 0.17 / 0.06 |
| 13 | false pass | 0.28 / 0.16 | 0.33 / 0.23 | 0.36 / 0.27 |
| 15 | false stop | 0.47 / 0.48 | 0.48 / 0.48 | 0.48 / 0.49 |
| 17 | false stop | 0.22 / 0.13 | 0.29 / 0.20 | 0.32 / 0.25 |
| 20 | false stop | 0.03 / 0.002 | 0.09 / 0.02 | 0.14 / 0.05 |
| 25 | false stop | - | 0.003 / 0.000 | 0.015 / 0.000 |

30-point gate (below it: 500 problems before any training claim).

| True gap | Error | q=0.35, n=200 / 500 | q=0.5, n=200 / 500 |
| --- | --- | --- | --- |
| 20 | false pass | 0.007 / 0.000 | 0.02 / 0.001 |
| 25 | false pass | 0.11 / 0.02 | 0.16 / 0.05 |
| 28 | false pass | 0.32 / 0.21 | 0.35 / 0.26 |
| 30 | false stop | 0.47 / 0.48 | 0.48 / 0.49 |
| 32 | false stop | 0.26 / 0.17 | 0.31 / 0.23 |
| 35 | false stop | 0.06 / 0.008 | 0.11 / 0.03 |

## Reading
- At n=200, a true gap 2-3 points from a threshold is misclassified about 20-35% of the time (near 50% at it);
  5 points away about 3-17%; 10 points away at most about 2.5%.
- Rerunning the two gate arms on all 500 problems narrows the interval by a factor of about 0.63.
- Report the observed interval next to the verdict (`scripts/s1_report.py` does, and flags a threshold inside it).
- If the target is the gap on MATH-500 itself and not on a larger pool, the 200-problem widths are somewhat smaller
  (the problem-sampling part by about 0.77), and at 500 only generation randomness is left.
- These cover problem and sampling noise only. They say nothing about protocol or harness differences, checkpoint
  choice, or the "forced answer closes half the gap" ratio, which is noisier than either of its two terms.
