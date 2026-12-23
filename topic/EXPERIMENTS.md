# T3 Method proposal and experiment plan (topic B)

Working name: **RISE-2** (Rotated Init, Scale-only on-policy distillation, Efficient 2-bit). Status: proposal; nothing has been run. All accuracy numbers below that are not ours are quoted from papers and marked as such.

## 0. The claim we want to be able to make (pre-registered wording)

"At about 2.14-2.3 bits per weight with a strictly scalar INT2/INT3 g128 format that runs on standard kernels, a randomized-Hadamard GPTQ init followed by at most 8 single-GPU hours of on-policy distillation that trains only group scales and norm gains recovers at least 80% of the reasoning accuracy that full-parameter on-policy QAT reaches with the same budget, and closes at least half of the gap between plain 2-bit PTQ and the best published 2-bit reasoning results (OnQ, ThinkBit)."

If E1 or E2 fails its kill rule, the claim is withdrawn or narrowed (rules in section 5).

## 1. Method

### 1.1 Format (efficiency claim, stated precisely)
- Weight-only, all linear layers of decoder blocks; embeddings and lm_head stay fp16 (same as OnQ and Reasoning-QAT; ThinkBit counts them separately).
- Asymmetric uniform INT2, group size 128 along the input dimension, one fp16 scale and one 2-bit integer zero point per group: **2 + 18/128 = 2.14 bpw** on quantized linears. This is the GPTQ/OnQ format.
- Optional 3-bit pinning of a fraction p of linear-layer parameters (INT3 g128: 3.14 bpw). Average = 2.14 + p. Default p = 0.125 gives **2.27 bpw**; p = 0 gives 2.14 bpw.
- Incoherence: each linear y = W x is stored as W = U Q V^T with Q the INT2 matrix and U, V randomized block-Hadamard transforms (random signs times Sylvester Hadamard blocks of size 2^k dividing the dimension; block size 128-512 for Qwen2 dims 1536/8960). At inference this needs a fast Walsh-Hadamard transform on the layer's input (V) and output (U), as in QuIP#/QTIP/QuaRot. A deployment variant keeps only rotations that can be merged offline (residual-stream and per-head V/O rotations, QuaRot/SpinQuant style) plus one online Hadamard before down_proj; E1 measures the fully online per-linear variant (an upper bound on what rotation can give), and E3 measures the mergeable variant.
- Kernel compatibility: Q is a plain GPTQ-format INT2 tensor; any INT2 GPTQ kernel plus an FWHT works (no codebook, no trellis decode). Reported HARP/QuIP# numbers (not ours) show 2-bit + RHT Llama-2-7B at 142 tok/s vs 61 tok/s FP16 on an RTX 5080, so FWHT cost is small relative to the memory saving. We will measure our own decode speed only if a kernel is available; we will not claim a speedup we did not measure.
- Calibration cost target: GPTQ with rotation for a 1.5-1.7B model < 0.5 GPU-h on a T4; recovery <= 8 GPU-h on one 24-80 GB GPU. Every run logs wall-clock and GPU type; the paper reports total GPU-hours including teacher rollouts.

### 1.2 Algorithm
1. **Calibration data**: 128 sequences x 2048 tokens of reasoning traces. Default: the BF16 model's own traces on math training prompts (self-generated, as FAQ/RECAP/SAGE/OnQ do); cheap fallback for T4: OpenR1-Math traces (R1-generated, matches R1-distill).
2. **Rotated GPTQ** per decoder block, sequentially (quantized outputs feed the next block): H = E[x x^T] from calibration; H_V = V^T H V; W' = U^T W V; GPTQ on W' with damp 0.01, block size 128, MSE-searched clipping per group; dequantize W_eff = U Q V^T.
3. **(Optional) termination-aware pinning**: on cached BF16 traces, for each linear l, quantize only l to INT2 and measure teacher-forced KL(teacher || student) averaged over (a) all tokens and (b) "termination positions": the `</think>` token, the 16 tokens before it, the answer box tokens, and the top-10% teacher-entropy positions. Pin the top-p parameters by score (b) at INT3. Compare against pinning by score (a) at the same p (H3).
4. **Scale-only on-policy distillation (E2)**: freeze integer codes; trainable = group scales (fp16 master copy in fp32), RMSNorm gains (and optionally zero points as continuous values rounded at export). Loop: sample student rollouts (temperature 0.6, max 8k tokens rising to 16k) on math prompts; score the visited prefixes with the frozen BF16 teacher; minimize token-level reverse KL (on-policy, as OnQ/Train-Where/OnlineQAT) with full-vocabulary KL on student-visited positions; AdamW lr 1e-4 for scales (they are small-scale parameters), cosine, grad clip 1.0. Budget is wall-clock-capped (8 GPU-h including rollouts).
5. Export: integer codes + updated scales; re-verify bit-exactness of the fake-quant model vs the packed format on 100 random groups.

### 1.3 Why it might work (and why it might not)
- For: incoherence removes the outlier columns that make INT2 g128 grids waste levels; ThinkBit and Reasoning-QAT show init quality matters (GPTQ start beats RTN start; ThinkBit at 1.7B: tuned GPTQ start 32.6 vs full 43.0 after QAT, 18.5 vs 47.5 after recalibration, sampled MATH-500, HF mirror); Train-Where shows on-policy needs a viable init; on-policy KL corrects exactly the long-trace exposure bias that offline scale recalibration (ThinkBit Rec-h2) cannot see.
- Against: scalar rotation PTQ was chance-level at 2 bits in 2610.28537 (pipeline details unknown) and SpinQuant+GPTQ looped in 2603.04162; scales are ~0.8% of weights at g128 and may not have enough capacity (ParetoQ: at <=2 bits QAT "reconstructs" rather than compensates). E1 and the E2 factorial test both objections directly.

## 2. Baselines

| Baseline | Why | How we get it |
|---|---|---|
| BF16 teacher | ceiling | run |
| RTN INT2 g128 | floor | ours |
| GPTQ INT2 g128 (act-order, MSE clip, same calibration) | standard scalar PTQ | ours (pure PyTorch) |
| GPTAQ INT2 g128 | strongest closed-form GPTQ variant | ours if time (20-line change), else cite as not run |
| HIGGS-style Hadamard + Gaussian Lloyd-Max 4-level grid | prior "rotation + non-uniform scalar" | ours (E1 arm A4) |
| GSQ 2-bit | best simple scalar PTQ | official code if it runs on Qwen2/3; else not run |
| QTIP 2-bit (or YAQA/VPTQ) | VQ accuracy bar | official code; Qwen2 port is a risk; report "not run" if it fails in 2 h |
| EfficientQAT W2 g128 (Block-AP) | OnQ's init, fallback init for us | official code, budget-matched |
| Full-parameter OPD (OnQ-style, our reimplementation) at the same 8 GPU-h | the key matched-budget comparison | ours, same loop as ours with all latent weights trainable (STE) |
| OnQ, ThinkBit, ReasoningQAT (ICLR 2026), OnlineQAT reported numbers | best published 2-bit reasoning | quoted with their protocols, never mixed with ours in one column |

## 3. Models, data, metrics

- Models: DeepSeek-R1-Distill-Qwen-1.5B (E1, T4); Qwen3-1.7B (E2, directly comparable to OnQ/ThinkBit/OnlineQAT tables); Qwen3-4B and Qwen3-8B (E3, 80 GB GPU).
- Generation settings: temperature 0.6, top-p 0.95 (R1/Qwen3 recommended), max new tokens 8k in E1 (T4 constraint, stated) and 32k in E2/E3 for headline numbers; one fixed prompt template per model.
- Metrics:
  - Accuracy: MATH-500 (full set in E2/E3; fixed 100-problem stratified subset in E1), AIME 2024 + 2025 (60 problems, avg@16), GSM8K (full test in E2/E3; 200 in E1), GPQA-Diamond and a LiveCodeBench subset as held-out domains in E3.
  - Reasoning process: termination rate (closed `</think>` and a parseable `\boxed{}` within budget), loop rate (an n-gram of 20 tokens repeated >= 4 times in a 1024-token window, the 2606.02011 criterion), mean and median CoT tokens, correct-only CoT length.
  - Distribution: WikiText-2 perplexity (2048 context), teacher-forced KL on held-out BF16 traces (all tokens; high-entropy top-10% positions; termination positions).
  - Cost: GPU type, GPU-hours split into calibration, rollouts, teacher scoring, training.
- Answer checking: `math-verify` (Hugging Face) when installed, otherwise a normaliser plus sympy equivalence; the same checker for every arm.

## 4. Statistics (statistical-power)

- Unit of analysis: the problem. Samples per problem are nested within problem (avoid pseudoreplication); arms are compared paired by problem (mean per-problem accuracy difference, paired bootstrap 95% CI over problems, 10k resamples) and, for binary single-sample comparisons, McNemar.
- Quantization randomness (Hadamard signs, calibration subset) is a second source of variance: key arms use 2 quantization seeds in E1 and 3 in E2; we report both the per-seed results and the mean.
- Power (computed with `scripts/power_calc.py`, pure Python normal approximation and a paired simulation with heterogeneous problem difficulty; not with statsmodels, which is not installed here):
  - E1, 100 MATH problems x 2 samples, paired: power 0.78 to detect +10 points from a 15% base, 0.99 for +15 points. Two-proportion (unpaired) approximation: 0.81 for 10% vs 25%, only 0.52 for 10% vs 20%. So E1 can detect the large effect H1 predicts (>= 10 points) but not small ones; that is intended for a kill test.
  - E2/E3, MATH-500 x 4 samples: power ~0.75 for a 5-point paired difference at 50% base (0.57 for 4 points). Minimum detectable effect is about 5-6 points; claims below that will be reported as "no significant difference".
  - AIME 60 problems x 16 samples: power ~0.98 for 8 points at a 20% base, ~0.94 for 10 points with 8 samples. AIME claims below ~6 points are not made.
- Multiple comparisons: the confirmatory tests are pre-registered (H1 in E1; the init and trainables main effects in E2); everything else is exploratory and labelled so.

## 5. Experiments, kill/go rules, compute

### E1: init viability (smallest falsifying experiment; free T4) -> `notebooks/E1_rotated_scalar_init.ipynb`
- Model: R1-Distill-Qwen-1.5B, fp16.
- Arms: A0 FP16; A1 RTN INT2; A2 GPTQ INT2 (act-order, MSE clip); A3 Hadamard (two-sided) + GPTQ INT2; A4 Hadamard + Lloyd-Max 4-level scalar (HIGGS-like baseline); sanity A5 GPTQ INT3 (should be near 2504.04823's W3 numbers at 32k; lower at 8k); optional E1b: A3 + termination-aware pinning p = 0.125 vs generic pinning p = 0.125.
- Metrics: MATH-100 x 2 samples, GSM8K-200 x 1, 8k-token budget; termination, loop rate, CoT length; WikiText-2 ppl; teacher-forced KL (all / high-entropy / termination positions).
- **Kill/go (pre-registered):**
  - GO for H1 if A3 MATH-100 >= 20% AND A3 - A2 >= 10 points (paired bootstrap CI excluding 0) AND A3 termination >= 40%.
  - KILL the "PTQ init is enough" premise if A3 < 10% MATH-100 or A3 - A2 < 5 points. Then E2 uses a block-reconstruction init (EfficientQAT Block-AP with rotation), and the efficiency claim is restated with that cost included.
  - Sanity gate: A0 must reach >= 60% MATH-100 at 8k tokens (R1-1.5B is ~84% at 32k per 2601.14888); if not, fix the prompt/parser before reading any quantized arm.
  - E1b: keep termination-aware pinning only if it beats generic pinning by >= 5 MATH points or >= 10 points lower non-termination; else drop H3.
- Compute: GPTQ ~10-20 min per arm on a T4; generation ~20-50 min per arm (vLLM if it runs on the T4, HF batched generate as fallback); total about 4-6 h for A0-A5, +2 h for E1b. Fits one Kaggle session (12 h cap).

**E1 protocol amendments (2026-12-23, made before any E1 run; thresholds unchanged):**
- Four stages, each its own Kaggle kernel: `smoke` (8 MATH problems, A0 and A3; plumbing and speed only, not evidence), `core` (A0, A2, A3), `extra` (A1, A4, A5, A3 with rotation seed 1), `e1b`. Start `core` only after `smoke` passes, `extra` only if A0 passes the sanity gate, `e1b` only after a GO.
- Machine: Kaggle T4 x2, one arm per GPU.
- vLLM dropped (fragile to install on a T4). Sampling uses our own continuous batching on `transformers`, checked token-for-token against greedy `generate` on a tiny model.
- **Early loop stop**: a sequence is cut when some 20-token n-gram appears 10 times within its last 2048 tokens; it counts as truncated and not terminated. Stricter than the reported loop metric (4 times in 1024). It saves GPU hours; it would change a score only if such a loop later recovered.
- Teacher-forced KL traces now come from 16 OpenR1 training problems, not from A0's MATH test traces.
- If A0 fails the sanity gate the decision file leaves GO and KILL empty.
- Fixed before running: WikiText dataset id, a duplicated `<think>` in calibration text, and resume after a killed run.
- Budget: shared 30 GPU-h per week with topic A; topic B plans on at most 12 of them.

### E2: matched-budget factorial on Qwen3-1.7B (one rented 24-80 GB GPU, ~8-9 h per cell at most; 4 cells over 2-4 sessions)
- Factors: init {plain GPTQ, rotated GPTQ (or the E1 fallback)} x trainables {scales+norms, full latent weights with STE}; identical data, budget (8 GPU-h), rollout length schedule, teacher; 3 seeds for the two rotated cells, 1 seed for the plain cells if budget is short (stated).
- Output: accuracy-vs-GPU-hour curves (evaluate checkpoints at 1, 2, 4, 8 h on MATH-500 x 1 sample, final at x 4 plus AIME avg@16, GSM8K full).
- **Kill/go:** headline claim holds if rotated+scales reaches >= 80% of rotated+full's MATH-500 accuracy at 8 GPU-h and beats plain+full at 8 GPU-h. If scales-only < 60% of full: switch the trainable set to scales + rank-16 LoRA on MLPs (+~0.05-0.1 bpw as an fp16 low-rank path) and restate the format as "INT2 + low-rank", or report the negative result.
- Reference points (quoted, not ours, different protocols): Qwen3-1.7B W2 MATH-500 OnQ 69.33, ReasoningQAT 60.60, EfficientQAT 36.20 (OnQ Table 1); ThinkBit selected 73.0 (ThinkBit Table 6, HF mirror, its own strict sampled protocol; no GPU-hour figure found).
- Compute: 4 cells x <= 8 h + evaluation ~2 h each on an A100-80GB or L40S; roughly 40 GPU-hours total. Needs Shorya's go (paid compute).

### E3: scale-up and deployment check (80 GB GPU)
- Qwen3-4B and Qwen3-8B, the winning E2 cell vs GPTQ, EfficientQAT, and quoted OnQ/ThinkBit numbers; mergeable-rotation variant vs fully online rotation; decode throughput if an INT2 kernel + FWHT is available.
- Compute: ~8-9 h per model per method on one 80 GB GPU (8B OPD rollouts dominate); 2-3 sessions.

## 6. Threats to validity (scientific-critical-thinking)
- **Protocol mismatch**: published numbers use different AIME sets (24-26 vs 24/25 vs AIME-120), budgets (8k-32k) and samplers. We never put quoted and measured numbers in one ranking; we reproduce the 1-2 baselines that matter (GPTQ, EfficientQAT, full OPD) under our protocol.
- **Length confound**: a method can raise accuracy by stopping sooner or later. Report accuracy at fixed budgets, termination, loop rate and CoT length together.
- **Fake-quant vs real kernels**: E1/E2 evaluate dequantized fp16 weights; bit-exactness to the packed INT2 format is checked; speed claims only from measured kernels.
- **Selection on test**: no checkpoint selection on MATH-500/AIME (ThinkBit's stated limitation); select on a held-out slice of MATH train.
- **fp16 overflow on T4**: Qwen-family activations can overflow fp16; the sanity gate on A0 and a NaN/inf check on logits catch this.
- **Teacher-forced KL is a proxy**: used only for diagnosis and pinning, never as the headline.
- **Contamination**: R1-distill and Qwen3 may have seen MATH/GSM8K; this affects all arms equally but limits absolute claims; AIME 2025 is the cleanest set.

## 7. Logging
Each run writes `results/<run_id>/{config.json, metrics.json, generations.jsonl, timing.json}` and appends one line to `docs/run-log.md`. Seeds: torch/numpy/python seeded; Hadamard sign seed and calibration subset seed recorded separately.

## E2 amendment, 2026-12-23 (made before any GPU run; replaces the paid-GPU E2 above)

The E2 above needs a rented A100 (no go given) and its "80% of full" gate can pass with zero recovery. It is replaced by the staged free-T4 plan in `topic/reviews/method_redteam_and_e2_plan.md`, section 2. Summary:

- Metric: `rho = (A_arm - A_init) / (A_reference - A_init)` on the same problems, seeds and sampler.
- Start and reference: public Qwen3-1.7B W2 checkpoints (calibrated start; OnQ release), so E2 does not wait for E1. Verify their provenance in S0.
- S0 (CPU): compare codes and scales of the two checkpoints. S1 (about 3 T4-h, no training): harness validity, rotated start, closed-form scale refit, forced-answer baseline, code/scale swaps.
- S2 (about 11 T4-h): scales+gains against all-parameter training at the same token budget. KILL scale-only if rho < 0.3 with a flat curve. KILL the equal-budget claim if full beats it by 5 points or more. GO needs rho >= 0.5, gain >= 10 points with 95% CI above 0, within 3 points of full, and 5 points above the refit baseline. Otherwise GRAY: no more method compute, write the diagnostic.
- S3, S4 (ablations, 3 seeds) only after GO.
- If E1 kills rotation, drop rotation from the headline; S0-S2 are unaffected.
- E1 order: run `core` first; run `extra` only if A3 reaches 10%.

Hour figures are estimates, not measurements.

## E1 amendment 2, 2026-12-23 (after code review, before any GPU run; numeric thresholds unchanged)

Review: `topic/reviews/e1_code_review.md`.

- GPTQ arms use act-order (static groups), as pre-registered. The earlier code had it off.
- `extra` adds A2 and A3 without act-order. GO's "A3 - A2" uses the stronger of the two A2 baselines.
- If `core` says KILL, run the two no-act-order arms once before accepting it, in case act-order hurts at this bit width. A3 must still clear 20% and +10 points.
- Neither GO nor KILL: run `extra` (second rotation seed, Lloyd-Max grid) and report as inconclusive; no threshold changes.
- Scoring: only a boxed answer after `</think>` counts. The lenient score is logged as `correct_lenient`.
- E1b: termination positions now include the high-entropy positions of plan section 1.2; diagnostic traces that finished thinking are preferred.
- Smoke uses 24 problems (was 8). `core` runs A3 first.
- The GO rule has about 50% power at a true +10 points (review, finding 10, simulation).

## S2-swap: pre-registered rules (written 2026-12-23, before any S1 result was seen)

Seen when writing: S0's weight comparison (`results/s0-local/`). Not seen: any accuracy from S1. This is the
evaluation-only factorial in `scripts/s2_swap.py`, not the training screen called S2 above. It does not change
S1's or that S2's gates.

- **Cells:** codes x scales x RMSNorm gains, each from the calibrated start (0) or OnQ (1); zero points follow the
  codes. Same MATH problems, sampler and scorer as S1; S1's results are reused, not rerun. Pairing is by problem
  only: the sampler is seeded per batch run, not per problem, so arms do not share random numbers.
- **Run condition:** S1's `A_onq - A_start` is at least 15 points (S1's own "stop and fix the harness" line).
- **Attribution:** Shapley value of each factor over the eight cells (the three sum to the gap), as a share of the
  gap; 95% CI by resampling problems (10k). `codes x scales` is the 2x2 interaction averaged over gains, over the gap.
  No attribution if the gap on the factorial's problems is under 15 points or its CI touches 0. Then, in order:
  1. |interaction| >= 0.5 with CI excluding 0: **co-adapted** (positive) or **redundant** (negative). No single location.
  2. A share >= 2/3 with CI lower bound >= 0.5: **codes** or **scales**.
  3. Both CI lower bounds above 0: **split**. Anything else: **inconclusive**.
- **Gains:** "matter" if their Shapley effect is at least 5 points with CI excluding 0; "negligible" if the whole CI is
  within +/-5 points; else undetermined.
- **Refit control:** the closed-form scale refit on OnQ codes against S1's same refit on start codes (start gains),
  as a share of the gap. ">= 0.5 with CI above 0": OnQ's codes help even with scales that never saw OnQ's training.
  "CI upper bound below 1/3": they do not suffice under a generic fit. Else inconclusive. A refit beating the raw
  codes swap by 10 points (CI above 0) means that swap failed partly from scale mismatch.
- **Claim:** "codes carry it" needs rule 2 and a refit that does not say "do not suffice"; "scales carry it" needs
  rule 2 and a refit that does not say "codes help". A disagreement is reported as one, with no location claim.
- **Limits, fixed in advance:** a failed refit cannot show that codes hold nothing, because least-squares scales may
  simply be a weak fit. Termination rate is reported per cell beside accuracy. One checkpoint pair, one model
  (Qwen3-1.7B), one sampling run: a result is a statement about this pair, not about 2-bit recovery in general.
- **Cost (estimate):** eight arms, about 3.8 T4-h. `A_s2_refit_c0g1` (about 0.6 T4-h) is defined but off.

**Changed 2026-12-23, after S1's partial results** (engineering and arm completion; no threshold, rule, cell or default
arm changed). Seen when changing: the S1 table in `STATUS.md` (partial `A_onq` and `A_swap_scales` included).
- The same session first finishes S1's unfinished arms (`A_onq`, `A_refit`, `A_swap_codes`, `A_swap_scales`, in that
  order) under S1's fingerprint, generating only the problems missing from their jsonl files.
- The 15-point run condition is applied to the lowest and highest value `A_onq - A_start` can still end at; if that
  does not decide it, S1's arms run first and no S2 arm starts until the lower value reaches 15.
- Generation uses `scripts/fastgen.py` (preallocated KV cache, batch 8); the refit solve runs on the CPU in float64.
  Greedy and same-seed sampled outputs equal the original's on tiny CPU models; on a GPU only a 4-prompt greedy
  check runs in each worker.
- So a completed S1 arm mixes traces from two sessions, decoders and batch sizes (same sampler settings and scorer).
- The eight-arm cost above is superseded: 1,813 problems in 12 arm runs; about 60, 25 and 13 single-GPU hours at 40,
  100 and 200 tok/s per GPU (assumes 4,700 tokens per problem; T4 speed with `fastgen` not measured).
