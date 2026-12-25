# Findings (topic A): gap check

Date: 2026-12-23. Question checked: *Does low-bit PTQ (INT4/INT3/2-bit weight-only, GPTQ/AWQ/RTN,
NVFP4/MXFP4) erase the small RL update of a reasoning model and push it back toward its pre-RL
parent, concentrated at fork tokens; and can a parent-anchored quantizer (PAQ) fix it?*

## Verdict: PARTLY DONE

- **Method side (PAQ as written): largely done in pieces.** Every ingredient exists:
  delta-guided quantization (QuantLRM, 3-bit, AWQ-style; DAQ, FP8 delta-cosine scale search),
  a parent-contrastive PTQ objective (AAQ, W4A4 safety), and token-weighted GPTQ Hessians,
  including KL-weighted ones on reasoning traces (RSQ; QWER, 2612.01177, Dec 2026). A PAQ that is
  "KL-weighted Hessian + delta-preserving scales" would be judged an incremental combination
  unless the diagnostic gives it a reason to exist.
- **Diagnostic side: open.** No paper found in this search (a) quantizes both the RL child and its
  parent, (b) measures whether the quantized child moves *toward the parent* rather than in a
  random direction, (c) counts how often quantization flips RL-vs-parent disagreement tokens back
  to the parent's choice, or (d) compares an RL child with an SFT child of the same parent at
  matched delta-to-step ratio. 2511.15694 shows PTQ loses part of the RL gain (most at 0.6B) but
  has no quantized-parent control and no mechanism.
- **The core hypothesis may well be false, and there is a concrete reason (next section).**
  Treat the topic as "settle erasure vs noise", with PAQ as a conditional second half.

**Round 2 (later on 2026-12-23) narrows this: see "Gap check, round 2" below.**

## Biggest risk: "erasure" may not happen; the likely effect is noise

1. **Theory: RTN acts as subtractive dither on the delta.** Let w be a parent weight, δ the RL
   update, s the group step. Parent weights are continuous and not aligned to the grid, so the
   offset of w inside its rounding cell is roughly uniform. Then Q(w+δ) - Q(w) is s with
   probability about |δ|/s (sign of δ) and 0 otherwise, so **E[Q(w+δ) - Q(w)] ≈ δ**: RTN keeps the
   delta *in expectation* even when |δ| << s. Most weights keep the parent's code ("masking"), but
   the few that flip carry the whole delta. What is lost is signal-to-noise, not the mean. Under
   this model the weight-level *projection* retention <Q(W_RL) - W_P, δ> / ||δ||^2 is about 1 while
   the *cosine* retention is small, and the logit-space reversion coefficient is about 0.
   (This is my own derivation; it is the standard dither argument, not taken from a paper.)
2. **Evidence: 2611.00665** measured exactly this for a fine-tuned 7B: HQQ and NF4 at 4-bit kept
   >99% of the fine-tuning delta along its direction, yet behavior moved by 0.3x-1.3x and the
   direction of the move depended on how rounding errors were arranged, not on their size.
3. **Confound: noise alone raises entropy** (QeRL, 2510.11696: "quantization inherently increases
   the sampling entropy"). RL lowers entropy at forks; the parent has higher entropy there. So a
   noisy RL model *looks* more parent-like in entropy, "Wait" counts and length without any
   systematic pull toward the parent. Any reversion claim needs a matched-noise control.
4. **Bug in CONTEXT.md H2.** With R = KL(q||RL) / [KL(q||RL) + KL(q||parent)], R < 0.5 means q is
   closer to the RL model, not to the parent, and pure noise already gives R slightly below 0.5.
   R cannot detect reversion by itself. EXPERIMENTS.md replaces it with a logit-space reversion
   coefficient, a delta-survival coefficient (which cancels shared quantization noise by also
   quantizing the parent) and a flip-to-parent rate, each against a noise-matched control.

Where erasure *could* still be real, and is worth testing: GPTQ's error feedback and Hessian
(calibrated on generic text where parent and child agree) are not dither; non-uniform FP4 grids
(NVFP4/MXFP4) have finer steps near zero, where RL deltas sit (2511.08567), which predicts *better*
delta survival in FP4 than INT4; and 2-bit/3-bit groups where s is large relative to almost every
delta. Unlearning (2410.16454) shows a large empirical restoration effect at 4-bit, so the
mechanism question is open in practice even if the dither argument says it should not be.

## What is still new (if E1 comes out either way)

1. **The measurement itself** (both outcomes publishable as a short paper or workshop paper):
   delta survival and reversion of RL-tuned reasoning models under INT4/INT3/2-bit RTN, GPTQ and
   NVFP4/MXFP4, with quantized-parent and matched-noise controls, an SFT child of the same parent,
   and the flip-to-parent rate at RL-vs-parent disagreement positions (the ~4% of tokens that carry
   ~90% of the RL gain per 2610.24663).
2. **If erasure is real** (delta survival < ~0.8 and reversion above the noise control): PAQ is
   justified, and the novel pieces are the parent-referenced token weights KL(RL||parent) (QWER
   weights by KL(FP||quantized), RSQ by attention) and a delta-direction constraint inside GPTQ at
   INT3/INT4 (DAQ only did FP8 scale search). Must beat QuantLRM, QWER-style weights, RAC/RECAP-style
   trace calibration, and DAQ ported to INT.
3. **If it is noise** (nearest still-open variant): reframe as *"quantization does not undo RL; it
   drowns it"*: measure the RL-delta signal-to-noise ratio at RL-active positions, show that
   entropy/length "reversion" is explained by the noise control, and test whether allocating
   precision by RL-delta SNR (a parent-aware mixed-precision or noise-shaping rule, e.g. pushing
   GPTQ's error orthogonal to the RL delta in activation space) beats QuantLRM and QWER. This keeps
   the parent as the reference but changes the claim from "reversion" to "SNR".

## Closest prior work (overlap matrix: problem / method / data / claim)

| Paper | Problem overlap | Method overlap | Data/setting overlap | Claim overlap | What it lacks for us |
|---|---|---|---|---|---|
| [2611.00665 Audit at the Precision You Deploy](https://arxiv.org/pdf/2611.00665) | High (does quantization change a fine-tuned trait) | Medium (delta-direction retention, error rearrangement) | Low (one SFT'd 7B, first-token preference, HQQ/NF4) | Opposite sign: delta preserved, behavior shifts both ways | No RL, no reasoning, no parent comparison of outputs, no GPTQ/INT3/FP4 |
| [2511.15694 Impact of Quantization on LRM RL](https://arxiv.org/html/2511.15694v1) | High (PTQ after RL loses gain) | Low | High (Qwen3 GRPO, math) | Partial: "PTQ retains most RL gain at 4B-8B" | No quantized base, no delta/reversion analysis, no seeds; their only limitation is "more efficient quantization" as future work |
| [2602.02581 QuantLRM](https://arxiv.org/html/2602.02581v1) | Medium | High (uses the delta inside the quantizer) | High (Olmo-3 DPO->Think RL pair, R1 distills) | Low (accuracy only) | Never measures delta survival or reversion; no 4-bit gain; no limitations section ("practical direction to future research") |
| [2603.22324 DAQ](https://arxiv.org/html/2603.22324v1) | Medium | High (delta-cosine-preserving scales) | Low (FP8, toy SFT on DeepSeek-V3) | Low | Authors list INT4/INT3 and math/code as future work; data-free, no rounding control |
| [2612.01177 QWER](https://arxiv.org/pdf/2612.01177) | Low-medium | High (token-weighted GPTQ Hessian by per-token KL on reasoning traces) | High (3-bit GPTQ, reasoning model) | Low | Reference is the FP model itself, not the parent; accuracy recovery untested; one model |
| [2410.16454 Unlearning via Quantization](https://arxiv.org/html/2410.16454v3) | High (same mechanism, other setting) | Low | Low (unlearning benchmarks) | Analogous | Not RL/reasoning; mechanism argued, not measured per weight |
| [2511.07842 AAQ](https://arxiv.org/html/2511.07842v3) (scout) | Medium | High (parent-contrastive PTQ loss) | Low (W4A4 safety) | Low | No reasoning, no weight-only low bit, no reversion measurement |

Scoop risk: **medium-high.** The Penn State group behind QuantLRM (Suhang Wang and co-authors,
opened) also produced 2511.15694 (first author at Penn State, opened); the scout report links the
unlearning-quantization paper to the same institution (not re-checked). They hold delta-as-signal,
RL+PTQ and quantization-undoes-updates in one place. DAQ (Tencent) announced INT4/INT3 + math.
QWER (single author, Dec 2026) is one step from parent-referenced weights. Move fast on E1.

## Limitations / future work read in the closest papers

- 2611.00665: one model, one trait, first-token probabilities, HQQ/NF4 at one group size; explicit
  vs subliminal students differ in update size; mechanism from rounding to behavior unexplained.
- 2511.15694: no limitations section; future work "more efficient quantization techniques" and QAT
  before RL.
- QuantLRM: no limitations section; pseudo-fine-tuned Qwen3-1.7B did not converge.
- DAQ: "limited to FP8 (E4M3) quantization on a single model and a narrow set of evaluation
  metrics"; INT4/INT3 and math/code future work; assumes small delta.
- QWER: one model, 30 problems; gate changed after first result; 2,048-token KL windows vs
  32k-token generations; future work: test AIME recovery, compare with logit penalty.

## Search log (WebSearch; all on 2026-12-23)

Phrasings tried (abbreviated): quantization reverts RL fine-tuning to base model; PTQ erases RL
update / RLVR sparse delta 4-bit; quantization undoes alignment / RLHF safety lost delta weights;
quantization regress/revert toward base model GPTQ AWQ; delta-aware quantization reasoning INT4;
quantization erases fine-tuning knowledge, quantized behaves like base; QuantLRM fine-tuning
signals; quantization DeepScaleR-1.5B GPTQ AWQ; RL-trained vs SFT-distilled robustness to
quantization; quantization L1 length control; OpenReview 2026 pre-RL/base policy quantized;
quantization restores unlearned knowledge follow-ups; Path Not Taken / RL update sparsity; RL's
Razor; quantized reasoning base comparison RL gains lost GRPO INT4 INT3; quantization fork tokens /
high-entropy; fine-tuning-aware PTQ base reference delta; Delta-CoMe; quantization reactivates base
behavior; NVFP4/MXFP4 PTQ RL-tuned vs base; OpenReview ICLR 2027 quantization RL delta; RLVR
updates below quantization step bf16; parent-referenced KL-weighted Hessian GPTQ; token-weighted
calibration KL entropy; which post-training stage most fragile (Olmo 3); "erases/wipes out" RL
gains small models; "parent-anchored / base-anchored" quantization; quantized RL behaves like SFT
checkpoint / entropy. About 30 queries; about 40 pages opened. Sources: web search engine,
arXiv, ACL Anthology, OpenReview (one PDF fetch failed: openreview.net/pdf/ec6f07bd..., not
retried), Hugging Face. Not covered: arXiv/OpenAlex/Semantic Scholar APIs (blocked), patents,
grants, non-English venues, unindexed last-two-weeks preprints. **This is "no close prior work
found in the logged search", not "no prior work exists".**

## Gap check, round 2 (2026-12-23)

**Verdict unchanged: PARTLY DONE. Confidence: medium.** What is left is narrower than round 1 said.

### Corrections to round 1
1. **DAQ already claims movement toward the parent** ([2603.22324](https://arxiv.org/html/2603.22324), read
   through the Hugging Face paper page, sections 1-3). After FP8 quantization of an SFT'd DeepSeek-V3, the
   style score drops from 1.709 towards the base model's 0.215, and the authors read this as "regression
   toward base-model behavior". Their evidence is one score: no quantized parent, no noise control, no
   per-token analysis, no RL. So "nobody measures movement toward the parent" is too strong. Say: not measured
   with controls, and not for RL.
2. **DAQ's sign-preservation rate and cosine of the delta are weight-level retention metrics.** E1's
   weight-level numbers are a check, not a contribution. DAQ also notes these are undefined for AWQ and
   SmoothQuant, which rescale the weights.
3. **The dither argument is not ours.** [2611.38614](https://arxiv.org/pdf/2611.38614) (Yuan and Yuan,
   unlearning; lemma, sections 1-2.1 and the scope paragraph read) states it as Lemma A.1, E[change in Q(w)] =
   change in w, crediting Schuchman (1964) and Gray and Stockham (1993). Cite them.
   It also says where the protection **fails**: updates concentrated on near-zero weights (in their case
   because bf16 round-to-nearest writeback freezes larger weights) fall in one quantization cell and are lost.
   They observe it under FP4, per-channel GPTQ and pruning. This is a concrete route to H-erase that round 1
   missed, and 2511.08567 (RL updates sit on small weights) makes it plausible for RL. E1 now measures it
   (EXPERIMENTS.md 1.7, A2). Their open items include NVFP4, sub-4-bit and larger models; reasoning RL is not
   covered.
4. **A size-matched noise control is not new either:** 2611.00665 uses one (opened in round 1).

### Other close work found
| Paper | What it shows | What it lacks for us | Status |
|---|---|---|---|
| [2611.32064 Fix How It Acts](https://arxiv.org/abs/2611.32064) | Merging a small LoRA update loses about 2/3 of its norm in BF16 and 93% in FP8/NVFP4; trains against the rounded weights | No RL reasoning, no behavior-toward-parent measure | abstract opened |
| [2605.15138 Forgetting That Sticks](https://arxiv.org/html/2605.15138) | Unlearning updates below the NF4 bin are lost and the knowledge returns; fixes it with a magnitude floor | Unlearning only | intro opened |
| [2611.04887 FourSight](https://arxiv.org/html/2611.04887) | NVFP4 inside RL training degrades rollouts while weights stay largely intact | About training in low precision, not quantizing a finished model | abstract opened |
| [2601.14888 Reasoning-QAT](https://arxiv.org/html/2601.14888) | PTQ, then QAT with distillation or RL, for reasoning models | No parent comparison | abstract opened |

### What is still open (claim only this)
For RL-tuned **reasoning** models under integer and FP4 weight quantization: (a) the delta measured in the
**output** space with the parent quantized the same way, (b) flip-to-parent counts at RL-vs-parent
disagreement positions, (c) both against an unbiased null, (d) RL against SFT from the same parent. No paper
doing these was found in the logged search.

### Search log, round 2
WebSearch: quantization erases RL gains, reverts to base; PTQ of RL model vs quantized base, delta survival
GRPO; fine-tuning removed, model moves back to parent; LoRA merge then quantize loses fine-tuning; model
diffing and quantization; RLVR fragile under quantization; vanishing delta, FP4 merge; dithered quantization
and noise control; quantized GRPO vs base, DeepScaleR / R1-Zero. Hugging Face paper search: quantized model
reverts to base; RL-trained reasoning models under PTQ. 11 queries, two sources. Late in the session `export.arxiv.org` was allowed and 2611.38614 was opened there. Not
covered: arXiv API search, Semantic Scholar, patents, non-English venues.

## Gap check, round 3 (2026-12-23)

Full report: `topic/survey/prior-art.md` (subagent; the orchestrator re-checked the abstracts of 2608.06564,
2612.06673, 2611.22186, 2612.01177 and 2612.33476, and the base-build section of 2608.06564).
**Verdict unchanged: PARTLY DONE, medium.** Claim the RL-reasoning measurement, not the design or the framing.

- **The reversion framing has a precedent.** [2608.06564](https://arxiv.org/abs/2608.06564) tests "quantization
  partially undoes instruction tuning, so the model drifts back toward its pretrained prior" with matched base
  builds at 3 bits, and rules it out as a general account (first-token margins; instruction tuning, not RL).
- **Quantizing both sides is established:** [2612.06673](https://arxiv.org/abs/2612.06673) (abliteration, with
  noise floors) and 2611.00665.
- **Threats to our measures:** flips at disagreement positions may just go to the RL model's runner-up token
  (subagent's inference); [2611.22186](https://arxiv.org/abs/2611.22186) finds shuffled and Gaussian versions
  of a quantization error do not reproduce the real error's effect; [2612.01177](https://arxiv.org/abs/2612.01177)
  v2 finds WikiText-calibrated GPTQ lengthens solved problems far more than self-trace calibration.
- **New E3 baselines:** [FisherQuant 2612.33476](https://arxiv.org/abs/2612.33476) and self-trace-calibrated GPTQ.

## Skills used

- `literature-review`: search boundary, cite-only-opened rule, "opened (scout)" marking, limits
  section in `survey/landscape.md`. Scripts not run (API access blocked).
- `paper-lookup`: routing (arXiv/ACL/OpenReview pages via WebFetch instead of the blocked APIs),
  reporting partial coverage.
- `citation-verification`: every cited link was opened and title/authors checked against the page;
  `verify_citations.py` not run (no network to Crossref/arXiv API); no .bib yet.
- `novelty-prior-art-check`: split the idea into problem/method/data/claim, 30 query variants over
  3+ sources, overlap matrix, named closest prior work, "found in logged search" verdict wording.
  `search_sources.py` / `overlap_matrix.py` not run.
- `scientific-critical-thinking`: found the R-index sign bug, the dither argument and the
  entropy-noise confound; turned them into competing hypotheses with distinguishing signatures.
- `experimental-design`, `statistical-power`: controls, units of analysis and sample sizes in
  `EXPERIMENTS.md` (Monte Carlo power run locally, pure Python, `/tmp/topica_power/sim.py`).
- `llm-compression`: GPTQ/RTN details, gptqmodel-not-auto-gptq rule, before/after gate with the
  same decoding settings; minimal GPTQ implemented in pure PyTorch for T4.
- `evaluating-llms-harness`: evaluation protocol for E2 (MATH-500/AIME, same prompts and decoding
  for every variant; lm-eval only for sanity tasks, custom vLLM loop for long CoT).

## First real-model measurement: E1 weight level, P1 (2026-12-23)

Data: `results/e1-weights-local/` (revisions and code commit in its README). CPU, one pair.
Intervals are 95% bootstrap over the 196 matrices; they do not cover pair-to-pair variation.

| Quantizer | pi (retention) | pi minus permuted-delta pi | pi minus noise pi | median RTN error / delta norm |
|---|---|---|---|---|
| INT8 | 1.000 [1.000, 1.001] | +0.0001 [-0.0003, +0.0004] | +0.0004 [+0.0000, +0.0007] | 5 |
| INT4 | 1.011 [1.007, 1.016] | -0.0025 [-0.0089, +0.0040] | +0.0093 [+0.0031, +0.0155] | 85 |
| INT3 | 1.023 [1.010, 1.035] | -0.0031 [-0.0180, +0.0117] | +0.0166 [-0.0017, +0.0341] | 181 |
| INT2 | 1.009 [0.949, 1.056] | -0.019 [-0.079, +0.030] | +0.021 [-0.053, +0.078] | 417 |
| NVFP4 | 1.006 [0.992, 1.019] | +0.006 [-0.002, +0.013] | n/a | 76 |
| MXFP4 | 1.59 [1.58, 1.61] | +0.006 [-0.003, +0.014] | n/a | 94 |

- The pre-registered weight prediction for erasure was pi < 1 (e.g. <= 0.8). It is not seen.
- The real RL delta is kept about as much as the same delta permuted within rows: no sign at the
  weight level that quantization treats the learned direction specially.
- The delta is tiny (median relative weight change 0.12%; median |delta|/step about 0.002 at INT4),
  so rounding error is far larger than it (INT4: 85x). "pi near 1" means preserved on average,
  buried in noise; it does not show the behaviour survives.
- pi near 1 is what dithering predicts in this regime, so this was a weak test of erasure.
- Which weights change grid level: 0.3% at INT4 (5% at INT8), and 96% of those move in the direction of the
  RL change (98% at INT8). So the few flips that carry the change mostly point the right way.
- **MXFP4 pi of 1.59 is a storage artifact, not retention.** The parent is stored in bf16 and MXFP4 block
  scales are powers of two, so many parent values sit exactly on rounding midpoints. Spreading each parent
  value within its own bf16 spacing (delta unchanged) gives pi = 1.006 on 9 matrices (layers 0, 13, 27),
  against 1.594 without. Do not use the MXFP4 row on this pair.

## Correction, 2026-12-23: 2612.01177 v2, and the skeleton's unopened citations

Read in part: [2612.01177 v1](https://arxiv.org/abs/2612.01177v1) and [v2](https://arxiv.org/abs/2612.01177v2) (20 Dec 2026, latest; no v3).
Round 1 above describes v1.

- **What v2 changed:** new title ("Does Three-Bit Quantization Make Reasoning Models Think Longer? It Depends on the
  Calibration Data"), 6 to 19 pages, now a preregistered study of calibration data against decoding rule. WikiText
  calibration makes solved MATH-500 problems about twice as long as self-trace calibration (log +0.69 [0.61, 0.77],
  their numbers) and lowers accuracy; the effect recurs, smaller, on R1-Distill-7B.
- **KL weighting:** no longer the contribution. It survives as an exploratory control, W3-cl: token weight
  1 + KL_t / mean KL, KL from BF16 to a 3-bit GPTQ model, on windows half from BF16 traces and half from that model.
  On MATH-500 it is within 0.2 points of self-trace GPTQ in accuracy (-1.2 vs -1.4); on AIME -12.5 vs -14.2, with no
  interval on the difference. v2 therefore does not show that the weighting recovers accuracy. It also differs from
  W3-self in calibration data, not only in weights.
- **Still holds:** token-weighted GPTQ by KL to the model's own full precision is prior work (cite v1 for the method).
  Parent-referenced weights are not in either version. The E3 baseline "QWER-style weights" stays as written.
- **Outdated above:** "accuracy recovery untested" and "one model" describe v1.
- **For E1:** our GPTQ-W3 is calibrated on WikiText-2, the setting v2 finds more damaging on its models. Read GPTQ-W3
  results with that in mind; the pre-registered plan is unchanged.
- **Citations:** GPTQ (2210.17323 v2) and AWQ (2306.00978 v6) are now opened (in part). The dither statement was checked
  in [2611.38614](https://arxiv.org/abs/2611.38614) (Lemma A.1), but Schuchman (1964) and Gray and Stockham (1993) are
  **not opened**: IEEE journal papers, and no official open copy turned up in a web search. The Kim, Jo and Kim paper is
  **not opened**: it is cited by 2612.06673 as to appear, an arXiv title search and a web search did not find it, and
  its Zenodo artifact host is blocked in this session.

## E1 weight level, P4 (RL) and C1 (SFT) from the same parent (2026-12-23)

Data: `results/e1-weights-local/`. CPU, descriptive only: no rule or verdict rests on it. Intervals are bootstrap
over 196 matrices and do not cover pair-to-pair variation.

| Quantizer | P4 pi (RL) | P4 pi minus permuted | C1 pi (SFT) | C1 pi minus permuted |
|---|---|---|---|---|
| INT4 | 1.014 [1.009, 1.019] | +0.010 [+0.003, +0.017] | 1.000 [1.000, 1.000] | -0.000 [-0.000, +0.000] |
| INT3 | 1.025 [1.011, 1.038] | +0.019 [-0.001, +0.038] | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.001] |
| INT2 | 1.047 [1.009, 1.082] | +0.094 [+0.052, +0.134] | 0.996 [0.993, 1.000] | +0.018 [+0.014, +0.022] |
| NVFP4 | 0.998 [0.994, 1.002] | -0.005 [-0.021, +0.009] | 0.998 [0.997, 1.000] | +0.003 [+0.002, +0.004] |

- As on P1, no weight-level erasure (pi < 1 by a meaningful amount) on either pair.
- Delta size: median relative weight change 0.11% for P4 (RL) and 17% for C1 (SFT), about 150 times larger. So
  "RL vs SFT" differs in delta size by two orders of magnitude, and any contrast needs matching on |delta|/step.
- 73% of P4's delta entries are exactly zero (C1: 1%). Both models are stored in bfloat16 (their `config.json`), so updates below bfloat16 spacing
  would vanish; that this is the whole cause is not verified. Check before using P4 for function-level claims.
  Checked the same day on all 196 matrices: the zero fraction is 9% where |parent weight| < 0.004 and 98% where it
  is >= 0.03 (bfloat16 spacing grows with size), it is 71-75% in every layer, and of the nonzero changes 64% are
  exactly one bfloat16 step. So the stored P4 update is mostly shaped by bfloat16 rounding, not only by training.
  P4 is therefore a weak replication pair: its "RL delta" is a coarse remnant of the trained one.
- P4 MXFP4 has permuted-delta pi 1.249 against 1.001 for the real delta. On P1 the MXFP4 row was a bf16 lattice
  artifact; do not read this row without the same de-latticing check.

**Correction after blind review (2026-12-23).** The weight-level "no erasure" statements above are about `pi`, which
compares the quantized child with the *unquantized* parent. Against the *quantized* parent (`T`, pre-registered as
exploratory in A2), INT2 gives 1.025 (P1), 0.655 (P4) and 0.980 (C1); INT4 gives 1.012, 0.992, 1.000. So "no erasure"
is not true of every measure: P4 at 2 bits keeps about two thirds under T. Also: at INT4 the quantized difference is
tens of times larger than the true change on P1 and P4, so a projection near 1 says nothing about behaviour. C1's
INT2/INT3/INT4 values are slightly below 1. Review: `review/blind-2026-12-23-weight-level.md`.

## E1 on P1, output level (2026-12-23): AMBIGUOUS

Data: `results/qr-topic-a-e1-reversion/` (64 traces, 163k tokens, float32, code a75b2a4e4b39; 17 traces hit the
4096-token cap). Sanity gate passed (INT8 S 0.999, repeat pass exact, delta cosine 1.0). Intervals are bootstraps
over traces; quantizer-seed spread is what the null bands cover. One model pair.

| Primary | S | null band (seeds) | 25% of update removed | verdict under the pre-registered rules |
|---|---|---|---|---|
| RTN-W3 | 0.708 [0.692, 0.724] | dither, K=19: [0.537, 0.764] | 0.493, below the band | PIVOT (noise) |
| GPTQ-W3 | 0.684 [0.660, 0.707] | dithered GPTQ, K=5: [0.447, 0.920] | 0.467, **not** below the band | AMBIGUOUS |

- **Joint verdict: AMBIGUOUS** (both primaries must agree). The GPTQ test could not have detected a 25% loss: its
  null band is too wide with 5 seeds (single seeds range from 0.58 to 0.79).
- Descriptive, not a verdict: at 3 bits about 70% of the RL-vs-parent output difference survives; at 4 bits 92-95%
  (RTN 0.951, GPTQ 0.924-0.933, weight noise 0.918-0.978).
- RTN-W3 shows no pull toward the parent beyond weight noise (rho difference -0.029 [-0.048, -0.010]). GPTQ-W3 is
  slightly above weight noise (+0.022 [0.005, 0.038]; flip-to-parent share +0.031 [0.018, 0.044]), but weight noise
  is not shaped like GPTQ's error and these intervals omit seed spread, so this is not evidence of reversion.
- Caveats from blind review (`review/blind-2026-12-23-e1-p1.md`): every dithered-RTN seed damages the parent more
  than plain RTN (ratio 0.88, inside the pre-set 0.8-1.25 window); a tighter match could close part of the 0.71 vs
  0.65 gap. There is no dithered run at 4 bits. S is a share of the output difference, not a measure of behaviour.

**Correction (2026-12-25).** In the E1 tables `gptq_w3` and `gptq_w4` are the mean of three calibration draws, not one
draw. Single draws at W3 are about 0.650, 0.749 and 0.652; at W4 0.921, 0.933 and 0.924 (mean 0.926). The injected
control and the dithered null use draw 0 only. Verdicts are unchanged.
