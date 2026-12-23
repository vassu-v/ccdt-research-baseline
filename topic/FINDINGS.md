# Findings (topic B): angle choice and gap check

Date: 2026-12-23. Inputs: `topic/survey/landscape.md` (35 opened papers), `docs/scouting/sub4-ptq.md` (killed-ideas table respected). Ideation files: `topic/survey/ideation/` (criteria, scores, matrix output). Novelty files: `topic/survey/novelty/` (manual search log, overlap matrix input and output).

## Answer first

**Chosen angle: budget-bounded 2-bit reasoning recovery with a strictly scalar format.** Start from an incoherence-processed (randomized Hadamard) scalar INT2 g128 GPTQ model, optionally pin a small set of termination-sensitive linear layers at 3 bits (about 2.14-2.3 bpw total), then run a short on-policy distillation from the BF16 teacher that trains **only group scales and RMSNorm gains**, under a hard budget of at most 8 single-GPU hours. The paper's claim, if the experiments hold, is that most of the reasoning recovered by OnQ-style full-parameter on-policy QAT (and by ThinkBit's 30-280 GPU-hour pipeline) comes from (i) fixing the init's outlier structure and (ii) re-fitting about 1.5% of the parameters on the model's own trajectories, at a small fraction of the cost and with standard INT2 kernels.

**Gap verdict: partly done (overlap matrix verdict "incremental").** Each ingredient exists somewhere; the combination, the budget claim and the factorial evidence for it were not found in the logged search (19 WebSearch queries plus page reads; scholarly APIs blocked, so the novelty gate was run with one source and confidence is medium-low, not the "high" the script printed). The neighbourhood is crowded and moving monthly (OnQ Oct 2026, ThinkBit Oct 2026, OnlineQAT and Train-Where Sep-Oct 2026). Scoop risk: high.

**Closest papers and what they lack**
1. OnQ (arXiv 2610.29378): same problem, format (W2 g128 asym) and models. Lacks: rotations; any parameter-efficient variant; any compute accounting (GPU-hours not reported; H100/H200, rollouts up to 16k tokens, 300-400 steps x 128 prompts).
2. ThinkBit (arXiv 2610.34886): strictly scalar 2.0-bpw mixed ternary/2/3, best reported 2-bit Qwen3 reasoning (8B: AIME@16 46.9 vs 71.2; 1.7B: MATH-500 73.0 vs 91.2, sampled). Lacks: rotations ("could be combined"); on-policy training; its cheap stage (scale + RMSNorm-gain recalibration, offline forward KL, codewords frozen) reaches 46.7 MATH-500. No GPU-hour figure found. Its future-work text names on-policy distillation from the bf16 teacher and RL after quantization as ways to close the gap.
3. Beyond 4 Bits (Microsoft, arXiv 2610.28537): shows short, cheap recovery works, but only for VQ codebooks (YAQA/VPTQ, ~2.3 bpw) and with offline data; finds scalar rotation PTQ (SpinQuant/QuaRot) chance-level at 2 bits. Lacks: a scalar answer and on-policy recovery.

Also close: OnlineQAT 2610.09346 (W2 OPD on Qwen3-1.7B, full params, small gain), Train-Where 2609.26708 (OPD after 253-820 GPU-h of QAD; RTN init gives no useful rollouts), Reasoning-QAT 2601.14888 (GPTQ init speeds QAT; offline KD), EfficientQAT 2407.11062 (scale-only E2E-QP, offline, not reasoning), RTAQ 2611.37751 (termination-aware 3-bit pinning, MoE experts only).

**Verified numbers that define the gap** (from the papers' own tables)
- Qwen3-8B AIME 24-26: BF16 71.85; best 2-bit OnQ 44.07; best prior QAT 28.15; GPTQ W2 0.00 (OnQ Table 1). The coordinator's "44 vs 72" is correct.
- Qwen3-1.7B: BF16 MATH-500 90.13, OnQ W2 69.33, EfficientQAT W2 36.20, GPTQ W2 2.53 (OnQ Table 1).
- R1-Distill-Qwen-1.5B: BF16 MATH-500 84.40, Reasoning-QAT W2 55.00, GPTQ W2 3.67 (2601.14888).
- Cost side: ThinkBit GPU-hours: none found in the HF mirror (earlier figures unverified, do not quote); ReasoningQAT ~80 H100-h for 1.7B W2; Train-Where 253-820 GPU-h QAD + 11-57 GPU-h OPD; QTIP ~12 h and AQLM ~38 h to quantize an 11B model (2603.04162).

## 1. Candidate angles (research-ideation, diverge then converge)

Context fixed before ideation: field = LLM weight quantization for reasoning models; constraints = one 16 GB T4/P100 free, or one rented 24-80 GB GPU for 8-9 h; success = publishable result that beats or matches strong 2-bit reasoning baselines with a scalar format and cheap calibration.

Ten raw candidates were listed (fork-token Hessians, termination-aware pinning, scale-only OPD, LoRA OPD, rotated init, non-uniform levels, per-group rotation selection, VQ-to-scalar distillation, test-time loop rescue, dynamic bit switching at fork tokens). Those already covered by the scout's killed-ideas table (token-weighted Hessians, reasoning-trace calibration, generic mixed precision, new VQ codebooks) were merged or dropped. Six went to scoring:

| Id | Candidate | Key assumption | Cheapest test | Strongest objection | Novelty |
|---|---|---|---|---|---|
| A1 | Diagnose: is 2-bit reasoning collapse a representation artifact (scalar vs rotated scalar vs VQ on long CoT)? | Rotation changes the failure mode, not just ppl | T4: GPTQ vs Hadamard+GPTQ at W2 on R1-1.5B, MATH subset + loop rate | 2610.28537 and 2606.02011 already cover much; a diagnostic alone is a weak paper | checked: partly done |
| A2 | Budgeted recovery: rotated scalar INT2 init + scale-only on-policy distillation, <=8 GPU-h | Rotated init gives usable rollouts; on-policy signal makes small parameter sets enough | T4 init-viability test (E1), then one 8 h run (E2) | Rotated scalar may still collapse at 1.5-1.7B; scale-only was weak offline in ThinkBit | checked: partly done / incremental |
| A3 | Termination-aware mixed 2/3-bit for dense reasoning models | A few linears carry most of the damage to `</think>`/answer commitment | T4: per-linear KL at termination positions, pin top 12.5% | May reduce to generic sensitivity (ThinkBit KronQ tiers) | checked: partly done (RTAQ is MoE-only) |
| A4 | Learned non-uniform scalar levels under incoherence | Gaussianized weights favour Lloyd-Max levels | trivial | HIGGS, PolarQuant, Q-Palette, GSQ non-uniform | checked: done |
| A5 | Fork/high-entropy-token-weighted objective | Damage concentrates at fork tokens | cheap | QWER, RSQ, Meta 2606.00206, OnQ Dynamic KL | checked: done (scout table) |
| A6 | Per-group selection among K random sign patterns before scalar INT2 | Selection gives vector-like shaping gain at scalar decode cost | trivial | Gain likely small; SignRot, block-rotation papers found by title | partly checked |

Scores from `evaluate_matrix.py` (weights disclosed in `topic/survey/ideation/criteria.json`: novelty 3, win plausibility 3, efficiency fit 2, compute burden 2 (lower better), scoop risk 2 (lower better), cheap falsifiability 2): A3 62.9, A6 62.9, A1 61.4, A2 60.0, A4 52.9, A5 48.6. Input-uncertainty intervals of the top four overlap almost entirely (A2: 40-77; A3: 43-83; A6: 43-77; A1: 41-76), so **the matrix does not separate them**. The choice below is a judgement, stated as such: A2 is the only candidate that answers the brief directly (efficient AND reasoning-preserving) and gives a clean, falsifiable headline; A1 becomes its first experiment (shared premise) and A3 becomes an optional bit-allocation component tested inside the same runs. A6 is parked: not reasoning-specific and its gain is probably small. The scoring is my rating, not a measurement.

## 2. Hypotheses (hypothesis-generation)

Observation: at W2 g128, GPTQ reasoning collapses to ~0; expensive on-policy QAT recovers most of it; VQ with short recovery holds better than scalar.

- **H1 (init).** Randomized-Hadamard incoherence plus GPTQ produces a scalar INT2 model whose long-CoT rollouts are usable (non-trivial accuracy, majority of traces terminate), unlike plain GPTQ. Prediction: on R1-Distill-Qwen-1.5B at W2 g128, Hadamard+GPTQ MATH-500 (subset) >= 20% and >= 10 points above plain GPTQ; termination >= 40%.
  Rivals: (a) gains come only from MSE clipping or calibration domain, not rotation (control: same clipping and data for both arms); (b) rotation helps ppl but not reasoning (2603.04162 saw rotation-based scalar methods loop) — measured directly by loop rate.
- **H2 (recovery).** From a usable init, on-policy distillation of group scales + norm gains reaches, within 8 GPU-h, at least 80% of the accuracy that full-latent-weight OPD reaches with the same budget. Prediction: 2x2 factorial (init plain vs rotated) x (trainables full vs scales) shows a strong init effect and a small trainables effect for the rotated init.
  Rivals: (a) the budget, not the method, decides (control: matched GPU-h, report the full curve); (b) improvement is length hacking (control: report accuracy at fixed budget, CoT length, termination); (c) gains are benchmark-specific (held-out: AIME, GPQA-D, LiveCodeBench subset).
- **H3 (allocation, optional).** At equal average bits (~2.27 bpw), pinning the linears whose 2-bit quantization most raises teacher-forced KL at termination and answer-commit positions beats pinning by generic all-token KL, on termination rate and MATH accuracy.
  Rival: both scores pick the same layers (measured: overlap of the two top-12.5% sets).
- **Null for the whole project.** Rotation does not make scalar INT2 viable at 1.5-1.7B, and cheap subsets cannot replace full-parameter recovery; then cost and accuracy trade one-for-one and the headline claim fails (still reportable as a negative frontier result, workshop level).

## 3. Gap check details (novelty-prior-art-check)

Decomposition (from `topic/survey/novelty/matrix.json`):
- Problem: 2-bit (~2.1-2.3 bpw) weight-only reasoning LLMs lose most long-chain accuracy; methods that recover it cost 30-800 GPU-h or need VQ/trellis kernels.
- Method: randomized Hadamard + scalar INT2 GPTQ init, optional termination-aware 3-bit pinning, on-policy distillation of scales and norm gains only, <=8 GPU-h.
- Data/setting: R1-Distill-Qwen-1.5B, Qwen3-1.7B/4B/8B; MATH-500, AIME24/25, GSM8K; termination/loop rates.
- Claim: matched-bit, matched-budget recovery close to 10-30x more expensive full-parameter pipelines, with a strictly scalar format.

Search: 19 distinct WebSearch queries (listed in `hits_manual.json`), each followed by page opens of every hit touching two or more dimensions. Shell APIs (arXiv, OpenAlex, Semantic Scholar) failed (blocked) and are listed as not searched. `overlap_matrix.py --min-sources 1` exited 0 with verdict "incremental"; the script's "high" confidence is overstated because the source gate was relaxed, so I report **medium-low confidence**.

Overlap (top 5): OnQ (problem same, method partial, data same, claim partial), ThinkBit (same/partial/same/partial), Reasoning-QAT study (same/partial/same/different), Train-Where (same/partial/partial/different), Beyond 4 Bits (partial on all four).

Limitations and future work read in the closest five:
- OnQ: no limitations section; scope is Qwen3, weight-only; objective comparison on one model; AIME 90 problems; GPU-hours absent.
- ThinkBit: "some two-bit reasoning traces still do not finish"; selection set overlaps test sets; future work: objectives that reward finishing traces, more families, MoE, faster 2/3-bit kernels; rotations "could be combined".
- Reasoning-QAT study: math-only training; cross-domain transfer weak at extreme low bits; empirical workflow, no new method.
- Train-Where: OPD depends on a viable QAD init (RTN produces no useful rollouts); four models, two bit widths.
- Beyond 4 Bits: interaction tested on one domain pair, one quantizer (YAQA), short budgets.
None of the five reports a rotated scalar init, a parameter-efficient on-policy variant, or an accuracy-vs-GPU-hour frontier for 2-bit reasoning.

**What is still new (if it survives E1/E2):**
1. First measurement of incoherence processing as the starting point for 2-bit reasoning recovery (scalar INT2, W2A16), including loop/termination rates.
2. Scale-and-norm-only on-policy distillation: a strictly scalar format is preserved, trainable state is ~1-2% of weights, and the result can be compared against ThinkBit's offline scale recalibration (46.6 MATH at 1.7B) and OnQ's full OPD.
3. A matched-budget 2x2 factorial and an accuracy-vs-GPU-hour curve, which no paper in the logged search reports.
4. (Optional) termination-aware pinning for dense models, extending RTAQ's MoE-only idea.

**Why it might still be "done" by the time we finish:** (Update 2026-12-23: the three December papers have since been read; see `topic/survey/closest_two.md` section 6. The verdict did not change. The text below predates that.) ConciseQuant (2612.24291), FisherQuant (2612.33476) and "Quantized Models That Think Too Long" (2612.12635) could not be opened (fetch rate limits) and are December 2026 reasoning-quantization papers; OnQ's group (with a Meta author) and the ISTA group (GSQ/HIGGS/QuEST) are one step away. Re-check these three before E2.

**Honest assessment of crowding:** 2-bit reasoning recovery is now a hot area (at least six papers in Sep-Dec 2026). The angle is a "make it cheap" paper whose value depends entirely on E1/E2 numbers; it is not a new mechanism. If E1 shows rotated scalar INT2 still collapses at 1.5B, the fallback init is block-wise reconstruction (OnQ's Block-AP gives MATH 36.2 at Qwen3-1.7B), which costs a few GPU-hours and weakens but does not kill the efficiency claim.

## 4. Decision and next step
- Go to T3/T4 with A2 (+A1 as E1, +A3 as an optional E1b arm). E1 is designed to falsify H1 on a free T4 in about 4-6 hours.
- Before spending rented GPU time on E2: re-open the three rate-limited December papers and OnQ's appendix (seed variance, compute).

## Note on ThinkBit figures (2026-12-23)

ThinkBit numbers in this file were re-read from the Hugging Face mirror of 2610.34886 (snapshot 2026-10-27); older values did not match it. The arXiv PDF could not be opened, so verify against the latest version before citing. Scoop risk: the authors list on-policy distillation after quantization as future work, and already train scales and RMSNorm gains with codes frozen (offline). The remaining delta of this topic is the on-policy loss on a rotated scalar start, under a small compute budget.

## 5. Gap check, round 2 (2026-12-23, before any GPU run)

**Verdict unchanged: partly done; confidence medium-low.** Nothing found in this round reports a rotated scalar INT2 init plus recovery that trains only scales and norm gains, or an accuracy-vs-GPU-hour comparison for 2-bit reasoning.

Sources: Hugging Face paper search and paper mirrors (full text), plus web search. arXiv itself is blocked from this container, so "excerpt only" means a search result described the paper and no page was opened.

| Paper | How read | What it does | Effect on us |
|---|---|---|---|
| OnQ 2610.29378 | full text via HF mirror, incl. appendix | Block-wise calibration, then on-policy distillation of latent weights **and** scales (W and s jointly), Dynamic KL, H100/H200, 128 prompts per step, 300-400 steps. Compute hours not reported. | Does not train a small subset. New number: **calibration alone gives Qwen3-1.7B W2 MATH-500 25.6** (Table 2), against 2.53 for GPTQ (Table 1). Its decoding is temperature 0.6, top-p 1.0, top-k 20 (ours: top-p 0.95). Seed SDs at 1.7B W2 are 0.3-3.5 points (Table 9). |
| ThinkBit 2610.34886 | method sections via HF mirror | Scalar 2-bit; states there is "no zero-point, codebook or rotation"; scale recalibration is one offline stage inside a five-stage pipeline. | Still no rotation and no on-policy scale training. |
| HARP 2605.29843 | first 25k characters via HF mirror | Learnable Hadamard-structured rotations for 2-4 bit PTQ; improves perplexity over fixed RHT; keeps about 90% of RHT decode speed. Reasoning benchmarks not seen in the part read. | **New**: a candidate stronger init and a baseline for E2 if E1's fixed rotation is close to the GO line. |
| Almeida Felicio 2612.11997 | abstract only (HF) | Failure taxonomy for compressed long CoT: uncalibrated 3-bit and pruning loop periodically; GPTQ 3-bit mostly produces long non-looping traces. | Supports reporting loop rate and truncation separately. |
| ConciseQuant 2612.24291 | excerpt only | Anti-overthinking penalty folded into rotation learning and GPTQ; W4A4 on Qwen3.5-9B. | Different bit width and failure. |
| FisherQuant 2612.33476 | excerpt only | Rotation-free trajectory-sensitive PTQ scoring; 3-bit grids. | Different bit width; no recovery training. |
| Think-Budget 2612.12635 | excerpt only | Shortens over-long reasoning at inference. | Inference-side; not a competitor. |

Read the last three in full before writing any novelty claim.

**What this changes.** The E1 GO line (A3 >= 20% on MATH-100) is now known to be demanding: OnQ's block-wise calibration, which optimises more than closed-form GPTQ does, reaches 25.6 on a model of similar size. The thresholds stay as pre-registered. If A3 lands between 10% and 20%, the reading is "rotation helps but PTQ init is not enough", and the next step is a calibrated init (rotation + Block-AP), not a moved threshold.

## Research skills used
- **literature-review**: search boundary and limits statement, cite-only-opened discipline, "opened by scout" and "not opened" markings, synthesis by theme in `landscape.md`. Its `search_log.py` was not run (no API exports to log); queries logged manually.
- **paper-lookup**: guided which record to open (abs vs HTML vs PDF) and full-text reading of key tables; its API scripts were not run (blocked).
- **citation-verification**: rule "a reference counts only if its page was opened and title/authors/year matched"; `verify_citations.py` could not run (Crossref/OpenAlex/arXiv APIs blocked), so all references are "verified by page open" only and the gate is reported as not run.
- **research-ideation**: diverge (10 candidates) then converge with `evaluate_matrix.py` (weights and intervals disclosed; result: top four not separable).
- **hypothesis-generation**: H1-H3 with predictions, rival explanations and controls; a project-level null.
- **novelty-prior-art-check**: four-dimension decomposition, 19 logged queries, overlap matrix via `overlap_matrix.py` (source gate relaxed to 1 and stated), closest-five limitations read.
- **statistical-power, experimental-design, scientific-critical-thinking, llm-compression, evaluating-llms-harness**: used for T3/T4 (see `topic/EXPERIMENTS.md`).

### 5.1 Closest prior test, and it is negative (added 2026-12-23)

**Version note (2026-12-23, from the PDFs):** the result below is in v1 of the paper only; v2 (2026-11-16) removed it without
a stated reason. Cite it as v1 and do not lean on it.

2610.28537 (Beyond 4 Bits), Appendix A.7, "Scale-only recovery of a scalar 2-bit model": Phi-4-mini, Hadamard rotation + activation-ordered GPTQ, g128, integer codes frozen, only group scales trained (forward KL, web data, 1,024-token context). Their result: average QA barely leaves the floor, GSM8K and HumanEval stay near zero, "With fixed codes, rescaling does not rescue the scalar model." Page opened on the Hugging Face mirror.

Differences from our plan: model, offline forward KL on web data, no RMSNorm gains, short recipe. So it does not decide our question, but it lowers the prior and must be cited. Full red team: `topic/reviews/method_redteam_and_e2_plan.md`.

