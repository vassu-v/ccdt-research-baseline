# Red team of the topic-B method, and a staged E2 that fits free compute

2026-12-23. Reviewed at `b76822b` on `topic-b-efficient-2bit`. Nothing here ran on a GPU. Paper numbers are quoted from pages opened through the Hugging Face paper mirror; protocols differ, so do not compare across rows. "Judgement" and "estimate" mark my own guesses.

## 0. Answer first

- **As written, the hypothesis is more likely to fail than to pass, and passing its current gates would not make it publishable.** Judgement: P(E1 meets its GO line) 0.15-0.25; P(scale-only gets at least half of the full-parameter recovery on Qwen3-1.7B, even from a good init) 0.25-0.35.
- The closest published test (rotated scalar start, scales-only recovery) failed (R1).
- In OnQ's tables a scale-only stage gets 24-56% of the full-parameter MATH-500 gain; ThinkBit shows a much smaller gap at 8B and 14B, but a large one at 1.7B (R2).
- "Standard INT2 kernels" is not true of what E1/E2 build (R4).
- **Best publishable framing:** a diagnostic, "which stored parameters carry 2-bit reasoning recovery", plus an accuracy-vs-budget comparison. A method claim is conditional upside. Realistic venue: workshop or TMLR (judgement).
- **Cost:** S0 free, S1 about 3 T4-h, S2 about 11 T4-h. Stopping after S2 costs about 20 T4-h including E1; the full path about 55 (5-6 weeks at 12 h/week).
- **Next step:** run S0 and S1 (no training) before writing more method code.

## 1. Red team, strongest first

### R1. The start is weak, and the nearest evidence is negative
- Beyond 4 Bits (2610.28537, App. A.7): Hadamard + activation-ordered GPTQ, scalar 2-bit g128, codes frozen, only group scales trained. Average QA barely left the floor, GSM8K and HumanEval stayed near zero: "With fixed codes, rescaling does not rescue the scalar model." Differences from us: Phi-4-mini, forward KL on web data, a short recipe, no norm gains, and (I infer from their 2.12 bpw) no zero points.
- Plain GPTQ W2 on MATH-500: 3.67 on R1-Distill-1.5B (2601.14888, Table 3), 2.53 on Qwen3-1.7B (OnQ 2610.29378, Table 1). E1's GO needs rotation alone to lift this to 20 or more. I found no opened evidence that it does.
- ThinkBit (2610.34886): from a tuned GPTQ start (its mixed-width tiers), scale + gain recalibration reaches 18.5 (24.1 with Hessian-weighted rounding), against 47.5 from its searched codes (Qwen3-1.7B, sampled MATH-500).
- E1's A3 grid (asymmetric, integer zero point) has about 17% more weight MSE than a zero-free midrise grid on Gaussian g128 data (0.136 vs 0.116 of variance, my calculation). A4 covers a related grid.

### R2. How much can scales-only recover?

**Degrees of freedom (Qwen3-1.7B).** 1409.3M quantized weights, 11.01M group scales (0.78%), 0.12M RMSNorm gains. Codes are 93% of the stored bits and scales 6% (16 of 274 bits per group). For one output row, rescaling moves the weights along only 16 fixed code directions (input 2048) or 48 (6144): 1/128 of all directions.

**Weight-space headroom is about zero for grid-search codes** (GPTQ or trained codes may differ). On 3,000 N(0,1) groups of 128, quantized with E1's grid search and then re-fitted by least squares with codes frozen (s = <x,c>/<c,c>), the remaining squared error falls by 0.11% (midrise grid: 0.08%). So gains must come from compensation at the output. That is real: ThinkBit's recalibrated scales correlate 0.07 with the weight-space fit, make block outputs slightly worse (relative error 0.079 to 0.094), yet cut next-token KL on WikiText-2 from 1.30 to 0.57. No counting argument bounds it, so look at measurements.

| Source (quoted) | Scales-only | Comparison | Share of the larger gain |
|---|---|---|---|
| OnQ Tables 1-2, 1.7B W2, MATH-500, one shared calibration (25.60) | EfficientQAT step-size stage 36.20 | OnQ, weights + scales, 69.33 | 0.24 (AIME 0.04; 9-benchmark mean 0.07) |
| Same, 4B (59.40) | 74.93 | 87.07 | 0.56 (AIME 0.32) |
| Same, 8B (65.00) | 75.00 | 90.60 | 0.39 (AIME -0.14) |
| ThinkBit 1.7B, sampled MATH-500, searched codes (14.8) | scales + gains 47.5 | short code QAT 43.0; long QAT on reasoning data 73.0 | not matched |
| ThinkBit, same reasoning mixture, 500 MATH **training** problems, 1.7B / 8B / 14B | 45.0 / 86.2 / 91.9 | code QAT 63.1 / 88.3 / 92.7 | gap 18.1 / 2.1 / 0.8 points |

- The OnQ rows are not like-for-like (the EfficientQAT stage is offline with its own data and budget), so read them as a lower reference for scale-only.
- The last row supports H2 at large sizes and contradicts it at 1.7B, our E2 model. Its token budgets may differ, and MATH-500-type scores are near saturation at 8B/14B.
- EfficientQAT (2407.11062) says of frozen-code fine-tuning such as PEQA that the 2-3 bit loss "cannot be fully recovered with limited trainable parameters". Its block-wise all-parameter stage also beats its step-size-only stage.
- OnQ Table 3 (all parameters, same start and token count): offline DKL 61.0, on-policy 69.4. The on-policy premium is real but was 8 points, not the bulk of the recovery.

**Expectation (judgement):** at 1.7B from a calibrated start, scales-only gets 0.2-0.5 of the full-parameter gain.

**The H2 metric is wrong.** "At least 80% of full-parameter accuracy" can pass with zero recovery (start 60, full 75: 80% of full is 60). With OnQ's 1.7B numbers it silently means 0.68 of the gain. Use `rho = (A_arm - A_init) / (A_full - A_init)`.

**A free rival explanation.** Training scales might only do what a closed-form per-row refit in the layer's input-Gram metric does (a 16x16 or 48x48 solve). It needs no training and must be a control.

### R3. Scales-only is not cheaper per token
The backward pass needs the dense dL/dW either way; a per-group gradient is a reduction of it. Full-latent training costs about the same per token and only needs more memory (fits T4 x2 with 8-bit Adam, estimate). So the efficiency claim rests on better sample efficiency, which nobody has shown. A 3.5 T4-h arm buys about 3.4M response tokens (estimate, section 2), roughly 25 times fewer than ThinkBit's recalibration stage (about 86M, inferred from 805M minus 719M) and about 30 times fewer than OnQ (about 1e8, my estimate).

### R4. Per-linear rotations break the "standard kernels" claim
- E1/E2 store `W = U Q V^T` per linear. Serving needs a transform before and after every linear: 7 x 28 x 2 = 392 per token on Qwen3-1.7B. A fast Walsh-Hadamard transform costs about 1% extra operations, but it is a custom kernel path.
- `ScaleLinear` applies them as dense b x b matmuls (b = 512), about 40% extra multiply-adds on the quantized layers (my count).
- The mergeable (QuaRot, 2404.00456) form is a different quantizer. RMSNorm gains must be folded into weights; one online transform stays before `down_proj`; `gate/up` get input-side rotation only. Qwen3's per-head `q_norm/k_norm` gains do not commute with a rotation of q/k outputs (Qwen2 has none). Its accuracy is unmeasured, so E1/E2 results do not carry over.
- Even unrotated, I did not verify any native 2-bit g128 GPU kernel. ThinkBit serves its 2-bit codes from 4-bit containers in vLLM and lists 2/3-bit kernels as future work. Say "plain per-group scalar format", not "runs on standard INT2 kernels".

### R5. Publishability
- **Novelty is thin.** PEQA (2305.14152) and EfficientQAT train scales with codes frozen; ThinkBit trains exactly scales + RMSNorm gains on Qwen3; Beyond 4 Bits A.7 ran rotated scalar + scales-only; OnQ does on-policy from a calibrated start. ThinkBit names on-policy distillation as future work (scoop risk). `FINDINGS.md` section 5 should record A.7: it is the closest prior test, and it is negative.
- **Equal bytes.** In ThinkBit's harness its own 0.52 GB 1.7B model (73.0, after a 2.1B-token stage) loses to Qwen3-0.6B at 8 bits (76.0, 0.64 GB) and to 1.7B Q3_K_M (84.3, 0.94 GB). Our 1.7B W2 with an fp16 embedding is 1.00 GB. An 8B at W2 is about the size of a 4B at W4 (2.19 vs 2.09 GB, embeddings at the same width); 4-bit g128 is reported near-lossless (2601.14888) and BF16 4B scores AIME 70.37 against 44.07 for OnQ's 8B W2 (inference across sources).
- **Math-only overstates recovery:** EfficientQAT at 1.7B gains 10.6 points on MATH-500 over calibration but 1.5 on OnQ's 9-benchmark mean.

### R6. Fix before any run
1. E2 in `EXPERIMENTS.md` needs a rented A100/L40S (about 40 GPU-h). At a rough 5x a T4 that is 200 T4-h, about 17 weeks of our share.
2. Replace the 80% metric with rho.
3. Trainables are 0.8% of weights, not the "1.5%" / "1-2%" in `FINDINGS.md`. Do not train zero points (EfficientQAT: s, z or both perform similarly).
4. Use Dynamic KL, not reverse KL (OnQ Table 4: 67.2 vs 63.0). The E2 code already defaults to it.
5. The LoRA fallback (rank 16 on MLPs) costs +0.125 bpw averaged over quantized weights, not 0.05-0.1, and is no longer a plain INT2 format.
6. `scripts/e2_scale_opd.py:66` passes `collect=` to `quantize_model` (`scripts/e1_lib.py:354`), which has no such parameter: `TypeError` on first call.
7. `ScaleLinear.forward` rebuilds every weight from `scale * codes` on every decoding step, several times the memory traffic of fp16 decoding (from reading the code). Cache dense weights during rollouts.
8. Resume drops Adam state and rounds the fp32 scales to fp16.
9. 16 rollouts per step gives only about 70 updates. Generate a buffer of 32, take about 8 updates on it, parameterize `s = s0 * exp(theta)`, and sweep the theta learning rate.

## 2. Staged E2 on free T4s (commit this before running)

**Public artefacts, so E2 does not wait for E1.** Teacher `Qwen/Qwen3-1.7B`. Start `BoyuannnZ/w2_1.7` (block-wise calibrated W2 g128: FP32 latents + scales + zero points). Full-parameter reference `BoyuannnZ/OnQ-Qwen3-1.7B-W2` (fake-quant BF16). The uploading account is not verified as the paper's authors; S0 checks consistency.

**Definitions.** `A(x)` = MATH-500 accuracy in our harness: temperature 0.6, top-p 0.95, 8k cap, loop stop, the same sampling seed per problem in every arm. `rho = (A_arm - A_init) / (A_OnQ - A_init)`. OnQ's own protocol differs (top-p 1.0, top-k 20, 32k cap), so we re-measure its checkpoint.

**Compute assumptions (estimates; measure in the first 10 minutes and rescale if off by more than 30%).** Hours are single-T4 hours.
- Decode: about 400 tok/s for quantized 1.7B at batch 16 (ideal about 550: 3.4 GB weights plus 115 KB KV per token per sequence at 320 GB/s). Teacher about 500.
- Train step: teacher forward + student forward/backward, about 13.6 GFLOP/token: about 800 tok/s.
- On-policy: 1 / (1/400 + 1/800) = 267 trained tok/s, so 3.5 h = 3.4M tokens.
- Eval at about 3.5k tokens/problem: 200 problems = 0.7M/400 = 0.49 h; 500 problems = 1.22 h.

| Stage | Purpose | T4-h | Runs when |
|---|---|---|---|
| S0 | parameter forensics, byte table | 0 (CPU) | always |
| S1 | harness validity and free controls | 3.1 | always |
| S2 | training screen | 11.3 | S1 valid |
| S3 | rotation and offline ablations | 8.7 | S2 GO |
| S4 | confirmation with seeds | 26.2 | S2 GO |

### S0. No GPU
Extract codes and scales from both checkpoints (for OnQ's fake-quant weights: step = smallest gap between a group's distinct values; zero point taken from the start checkpoint). Report: zero-point agreement (OnQ holds z fixed, so this checks provenance); fraction of codes changed; median relative scale change; share of `||W_OnQ - W_init||^2` explained by rescaling the start codes; whole-model bytes. Diagnostic only. Over 30% of codes changed with under 25% explained lowers the H2 prior (scales can still compensate at the output, so no kill).

### S1. About 3 T4-h, evaluation only, a fixed random 200-problem MATH subset
| Run | Arithmetic (h) |
|---|---|
| FP16 teacher (check logits for inf/NaN; else fp32 for all arms, 6.9 GB fits) | 0.4M/500 = 0.22 |
| Calibrated start; OnQ checkpoint | 2 x 0.49 |
| Rotated GPTQ on Qwen3-1.7B (quantize 0.25 + eval 0.49) | 0.74 |
| Closed-form scale refit of the start (Gram pass 0.1 + eval 0.49) | 0.59 |
| Forced answer appended to the start's unfinished traces | 0.05 |
| Swaps, 100 problems: start codes + OnQ scales/gains; OnQ codes + start scales/gains | 2 x 0.24 |

Gates and readings:
- **Validity:** `A_OnQ - A_init >= 30` points: keep n = 200. 15-30: use 500 problems for S2's final evals (+2.2 h). Under 15: stop and fix the harness.
- **Rotated start:** within 5 points of `A_init` or better: keep the rotation claim alive for S3. More than 15 below: drop it. In between: keep it only as a secondary arm.
- **Forced answer and refit:** these are baselines the method must beat. If forced answers close half of the OnQ gap, the problem is mostly termination; re-scope.
- **Swaps:** first hybrid near OnQ: recovery sits in scales (H2 up). Second near OnQ: it sits in codes (H2 down). Both near the start: co-adapted, uninformative.

### S2. About 11 T4-h, one training seed per arm (a screen, not evidence)
| Step | Arithmetic (h) |
|---|---|
| Teacher traces on decontaminated OpenR1-Math prompts: 0.75M tokens for the LR sweep, 0.25M held out | 1.0M/400 = 0.7 |
| Offline LR sweep: theta {3e-4, 1e-3, 3e-3}; latent weights {1e-6, 5e-6, 2e-5} | 6 x 0.75M/800 = 1.6 |
| ON: scales + gains, on-policy Dynamic KL, 3.4M tokens | 3.5 |
| FULL: all latents (STE) + scales + gains, same loss, prompts and tokens | 3.5 |
| Evals: ON, FULL, and ON with each linear's theta replaced by its mean (200 problems); half-budget checkpoints (100) | 3 x 0.49 + 2 x 0.24 = 1.95 |

Kill/go, on paired MATH-200:
- **KILL scale-only:** `rho < 0.3` with a flat curve (half to full budget gains under 5 points). If still rising, one extension of +50% tokens (+1.8 h), then the same rule, final.
- **KILL the equal-budget claim:** `A_FULL - A_ON >= 5` points (about 8% false kill if truly equal; about 90% power if FULL is truly 10 ahead).
- **GO:** `rho >= 0.5`, and `A_ON - A_init >= 10` with a 95% CI above 0, and `A_ON >= A_FULL - 3`, and `A_ON >= A_refit + 5`.
- **Anything else is GRAY:** no more method GPU; write the diagnostic.
- If the per-linear-mean ablation keeps 70% or more of ON's gain, the mechanism is per-layer rescaling: change the claim.

### S3. About 9 T4-h, after GO
| Run | Arithmetic (h) | Gate |
|---|---|---|
| Mergeable-rotation start, eval | 0.25 + 0.49 | use it in S4 if within 5 points of the per-linear start; else no kernel claim |
| ON recipe on the per-linear rotated start | 3.5 + 0.49 | rotation stays only if rotated + recovery >= calibrated + recovery - 5 |
| OFF: offline Dynamic KL, same trained tokens | data 2.2M/400 = 1.5, train 2.0, eval 0.49 | claim "on-policy matters" only if ON - OFF >= 5 |

### S4. About 26 T4-h, after GO
Default start is the calibrated one. If rotation survives S3 and is to be claimed, move every seed to that start and rerun seed 0 (+7 h). 2 more training seeds x {ON, FULL} x 3.5 h = 14 h; all 500 MATH problems for the 6 trained checkpoints, the start and OnQ: 8 x 1.22 = 9.8 h; MMLU-Redux-200 + GSM8K-200 on the same 8: 8 x 0.3 = 2.4 h. AIME is left out of the confirmatory set at 1.7B (scores near the floor for most 2-bit arms, and 8k truncates).

Claim gates, all pre-registered:
1. Mean rho over 3 seeds at least 0.5, bootstrap lower 95% bound at least 0.35.
2. `A_ON - A_FULL` lower 95% bound above -5 points.
3. ON beats the forced-answer and refit baselines by 5 points or more, same sign in every seed.
4. No drop on the non-math set against the start.
5. Any deployment claim: with a 2-bit embedding and head, beat Qwen3-0.6B at 4 bits at equal bytes in our harness (+about 0.5 h). Otherwise claim a training-budget result only.

### Seeds and power
- Unit: the problem. Average over seeds per problem, then paired bootstrap over problems (10k); McNemar for single-seed pairs.
- Minimum detectable paired difference (80% power, two-sided 0.05, discordance 0.2-0.3): n=100 12.5-15.3 points; n=200 8.9-10.8; n=500 5.6-6.9.
- Simulated rule "GO if rho >= 0.5 and gain >= 10 with CI > 0; KILL if rho < 0.3" (start 25, full 65, item correlation 0.6, one sample):

| True rho | n=200 | n=500 |
|---|---|---|
| 0.25 | KILL 0.73 | KILL 0.83 |
| 0.50 | GO 0.51, KILL 0.01 | GO 0.51 |
| 0.65 | GO 0.97 | GO 1.00 |

With a 25-point gap instead of 40 (n=200): KILL 0.62 at rho 0.25, GO 0.88 at 0.65. S2 separates clear cases only; a true value near a threshold is a coin flip, hence GRAY and S4.
- S2: one training seed. S4: three per trained arm. OnQ's Table 9 SDs are evaluation seeds only, so measure training-seed spread ourselves.

### Budget and calendar
E1 about 6 + S1 3.1 + S2 11.3 + S3 8.7 + S4 26.2 = **about 55 T4-h**, 4.6 weeks at 12 h/week (about 6 with 30% slack). Stopping after S2: about 20. Each session stays under 12 h with checkpoint/resume; S2 takes two. If Kaggle bills quota per session hour, not per GPU (unverified; check on the first run), using both T4s roughly halves this.

Proposed E1 amendment, before any run: run `core` first and `extra` only if A3 reaches 10% (saves about 3 h in the likely case).

Code still needed for E2: checkpoint loaders, a full-latent STE linear, the closed-form refit, forced-answer decoding, and fixes 6-9.

## 3. Pivots

| E1 result | Action |
|---|---|
| GO (A3 >= 20 and >= A2 + 10) | E2 unchanged (still from the calibrated start); S3 tests rotation |
| Gray (A3 10-20, or A3 - A2 5-10) | Read A4 first; if still unclear, one midrise-grid run on a fresh 100 problems, same thresholds |
| KILL (likely) | Drop rotation from the headline. S0-S2 are unaffected. Do not pay 3-4 h for a rotated block-wise calibration unless S1's rotated Qwen3 start disagrees with E1 |

If S2 returns KILL or GRAY:
- **P1 (recommended).** Diagnostic paper: codes vs scales vs gains by swapping released calibrated and recovered checkpoints across sizes and bit widths, closed-form vs trained refit, and the termination share. Mostly evaluation. Run a novelty check first; ThinkBit and ParetoQ (2502.02631) cover parts.
- **P2.** Sparse on-policy code repair: latents only for the few percent of groups where S0 shows changes concentrate (only if they do).
- **P3.** A 2/3-bit mix aimed at termination. Weak novelty (`FINDINGS.md` lists RTAQ; I did not open it).
- **P4.** If rho is under 0.3 and code changes are diffuse, stop topic B and give the hours to topic A.

## 4. Pages opened
2610.29378 (OnQ, incl. appendix), 2610.34886 (ThinkBit; many table bodies missing from the mirror), 2407.11062 (EfficientQAT, first 60k characters), 2502.02631 (ParetoQ, first 50k), 2610.28537 (Beyond 4 Bits), 2305.14152 (PEQA, abstract and introduction), 2404.00456 (QuaRot, parts), 2601.14888 (QAT study, parts). Model repos: the two named in section 2 (cards, configs, file lists; no weights downloaded). Qwen3 and R1-Distill `config.json` files for parameter counts.
