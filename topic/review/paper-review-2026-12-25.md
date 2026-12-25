# Review of topic/PAPER.md (2026-12-25)

Scope: PAPER.md and the P1 VERDICT.md only. Honest negative-style paper; the "ambiguous" label follows the stated rules. Main weaknesses are evidential.

## Must fix

1. **The pre-registered follow-up was not run** (N=128 once, plus P4), so the paper reports an unfinished decision procedure on one pair.
   Fix: run it, or give the reason and what was known when it was dropped. N alone will not narrow a seed-driven band; any added GPTQ seeds are a labelled deviation.
2. **Rule amendments are not auditable.** "Loosened once" (PIVOT) does not say what changed, and RTN's PIVOT is one of the headline readings.
   Fix: table each amendment with date, old rule, new rule, results seen by then, and both verdicts under the old rules.
3. **Method cannot be reproduced.** Missing: how 25% of the update is removed; weight-noise, dithered-RTN and dithered-GPTQ construction; scale, symmetry and group size for output-level quantization (128 is stated for the weight check only); seeds; MATH-500 selection; parent-KL and tail-bin formulas; code and library versions.
   Fix: add a method appendix; include VERDICT's model revisions (ad9f0ae..., e3f524c...) and code commit a75b2a4e4b39, with an anonymised code link.
4. **Many numbers are not backed by VERDICT.md**: position, disagreement and length-cap counts; paired differences in Table 2 rows "S below weight noise" and "S below dithered RTN"; all of Table 3; all of Table 4 and the 4.2 cosines and bin values.
   Fix: ship the result files that produce them. (Not checked here; not claimed wrong.)
5. **Citation overreach, intro.** "Small and on low-magnitude weights" cites 2505.11711, whose abstract reports sparse updates (5-30% of parameters), not small size or low magnitude.
   Fix: cite it for sparsity only; keep the other two for magnitude after checking them.

## Should fix

6. **RL-vs-parent difference is confounded** by dtype (float32 child, bfloat16 parent) and chat template. S is then not a share of the "RL update", as title and question say.
   Fix: cast both to one dtype before quantizing and rerun, or retitle to "RL-vs-parent difference".
7. **RTN "reads as noise" is weak.** S inside a prediction band of half-width about 0.11 is not equivalence; the injected control clears the lower edge by only 0.044, from one injection.
   Fix: injection dose-response (10/25/50%) with replicates; state a minimum detectable erasure in S units; set an equivalence margin in future work. Say "PIVOT criteria met" wherever "reads as noise" appears.
8. **Missing controls:** permuted or sign-shuffled update; weight noise matched on parent KL (0.131 vs RTN 0.118); dithered GPTQ on calibration draws 1 and 2; traces sampled from the parent; an output-level SFT contrast.
   Fix: run at least the permuted update and parent-sampled traces, or narrow the claims.
9. **Weight noise is itself seed-unstable** (3-bit S 0.634, 0.634, 0.729; rho 0.248, 0.191, 0.065). GO conditions against its 3-seed mean, and "GPTQ slightly above noise in rho", are fragile.
   Fix: report per-seed values and more seeds; bootstrap over seeds as well as traces.
10. **GPTQ GO was nearly unreachable:** it needed S below 0.447, stronger than the injected erasure (0.467). The text only says PIVOT could not be decided.
    Fix: state that the GPTQ arm had no power in either direction at 25%.
11. **4-bit sentence in the abstract** (92-95% kept) invites reading as survival; weight noise gives 0.943 there and there is no null band.
    Fix: add the noise value beside it. Fill Noise-4 rho in Table 1 (0.011 [0.001, 0.020]).

## Minor

12. GPTQ is compared with dithered *RTN* in Table 2; a reader expects dithered GPTQ (0.683 vs 0.684). Fix: say this is the pre-registered comparator.
13. Dither lemma: add its conditions (|update| < step, phase uniform and independent; 2611.38614 Lemma A.1).
14. 2608.06564: say the test was on whether-to-call decisions, and that the source leaves reversal open for some models.
15. "Project owner" in 3.4 is odd in an anonymous paper. Fix: "one author".

## Number check against VERDICT.md

All S, rho, intervals, bands, K, KL, ratios, injected values, dithered seed values and ranges that appear in VERDICT.md match to rounding. sd 0.053/0.078, both bands and the t-interval [0.625, 0.676] are consistent with the seeds. Exceptions are only the absences in item 4.

## Citations

| ID | Status |
| --- | --- |
| 2505.11711 | abstract opened: partial support (item 5) |
| 2611.38614 | abstract and first 100k characters of HTML: supported |
| 2608.06564 | abstract and HTML: supported (App. A.18); the abstract alone does not show it |
| 2611.00665 | abstract and HTML: supported (over 99% of delta kept; per-layer error-matched Gaussian noise) |
| all others | unchecked |

Checks used a fetch tool that summarises pages; quotes were not compared by eye.

## What would change the verdict on acceptance

Items 1-3 and a permuted-update control. Without them this is a protocol note with one inconclusive case, not evidence about RL updates.

## What we changed (2026-12-25, no new runs)

| Item | Change |
|---|---|
| 1 | Stated as not run and as a deviation: N=128 as coded does not fit one free Kaggle session and no more GPU time was allocated; what was known when dropped. |
| 2 | Table 0 lists A1-A7 with old/new rule and results seen; verdicts under the old rules given (RTN PIVOT exists only because of A4). |
| 3 | Appendix A added (quantizers, injection, seeds, MATH-500 selection, formulas, revisions, script hash, recorded versions). a75b2a4e4b39 is the script's SHA-1 prefix, not a git commit. Anonymised link not made. |
| 4 | Source files named per table. Table 4 intervals recomputed from `weights_rows.jsonl`. Files not yet packaged for release. |
| 5 | 2505.11711 and 2507.17107 cited for sparsity only, 2511.08567 for low magnitude (from project reading notes; arXiv was unreachable for a recheck). |
| 6 | Retitled and reworded to "RL-vs-parent difference". Not rerun with one dtype. |
| 7 | "Reads as noise" replaced by "meets the PIVOT criteria"; detection thresholds in S units; dose-response and margin listed as future work. |
| 8 | Claims narrowed; missing controls listed. None run. |
| 9 | Per-seed weight-noise, GPTQ-draw and dithered-RTN values given. No added seeds; no bootstrap over seeds and traces (per-trace sums were not saved in the result files). |
| 10 | States the GPTQ arm had no power in either direction at 25%. |
| 11 | Weight-noise 4-bit value in abstract and text; Noise-4 rho and KL filled. |
| 12-15 | Comparator noted; lemma conditions added; 2608.06564 scope stated; "one author". |

Found while fixing, beyond the review: the draft said the GPTQ verdict used calibration draw 0. The code (`pool_seeds`, script hash a75b2a4e4b39) pools all three draws into
`gptq_w3`; draw 0 alone is S 0.650, rho 0.221. The injected control and the GPTQ null band use draw 0 only. The same pooling applies to GPTQ-4 (draw 0: 0.921). The blind
review's "0.684, 0.749, 0.652" reads the pooled value as a single run.
