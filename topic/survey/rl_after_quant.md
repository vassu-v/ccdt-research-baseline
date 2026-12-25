# RL after 2-bit quantization: prior-work check (2026-12-25, no GPU used)

Question: after 2-bit weight quantization, can a small RL round (LoRA on frozen 2-bit weights, or training only scales/norms; reward for finished and correct answers) recover reasoning accuracy and termination?

## Verdict: partly done. Do not claim "RL after quantization" as new.
- Broad claim (RL helps recover a 2-bit reasoning model): **done** with full latent-weight QAT (rows 1-2). Confidence medium-high.
- Narrow form (plain dense 2-bit reasoning model, codes frozen, only LoRA or scales+norms, online RL, termination in the reward, no architecture change): **not found**. Confidence low-medium: one session, a fast-moving area, and one very close paper (row 3).

## Closest work (numbers are theirs; PDFs from export.arxiv.org, relevant sections read by search, not cover to cover)
| Work | Bits / what was trained | RL and reward | Models, result |
| --- | --- | --- | --- |
| 1. Reasoning-QAT 2601.14888 | W3 and W2 g128; full latent weights. GPTQ, then distillation (KD), then GRPO | GRPO, correctness. 250 steps, batch 64, group 8, max 32,768 (Table 7) | R1-Distill-1.5B, Qwen3-0.6B/4B. W2 1.5B MATH-500: GPTQ 3.67 to 55.00 (whole workflow; no W2 RL-only step seen). W3 1.5B: KD 78.2 to KD+GRPO 79.8. RL on RTN W3 without KD: 15.0 to 15.33 |
| 2. OnQ 2610.29378, Table 4 | W2; latent weights and scales, calibrated cold start, 400 steps | GRPO (RLVR); OPD+GRPO | Qwen3-1.7B MATH-500 / HumanEval+: start 41.4/3.66; GRPO alone 31.4/0.61 (**worse**); OPD+GRPO 66.0/4.27; OnQ (no RL) 67.2/10.98 |
| 3. LoopBit 2612.15928 (2026-12-10) | Ternary core frozen; only 16-bit low-rank loop corrections, norms, gates (extra passes per layer) | GRPO plus distillation advantage; score 0 if thinking not closed; length cost and near-cap penalty. 8 rollouts, 32 prompts/step, 150 steps, 8 B300 at about 6.2 min/step | Qwen3.5-4B: core +2.1, AIME 25/26 +6.5 at step 75. Math-only GRPO at 16K cap fixed capping but stopped too early on AIME (-7.1/-5.8). Says it did **not** run the same RL on the unlooped model |
| 4. QeRL 2510.11696 | 4-bit (NVFP4, MXFP4, NF4) frozen + LoRA r32 | GRPO, DAPO | Qwen2.5-3B-Instruct GSM8K: NF4 PTQ 57.5, NF4+LoRA+GRPO 76.1 (BF16 base 61.2). Not long-CoT reasoning models |
| 5. Kumar et al. 2511.15694 | 4-bit NF4 QLoRA; 8-bit STE | GRPO, correctness + format | Qwen3-0.6B to 8B base models, mean reward, 8B: QLoRA-4bit 0.556, full-precision GRPO 0.594 |
| 6. QES 2602.03120 | INT4/INT8 GPTQ; integer weights updated by evolution strategies, no backward | binary correctness | Qwen2.5-1.5B/3B, Countdown, GSM8K; an 8B INT4 case: GSM8K 64.14 to 82.64. No 2-bit seen |
| 7. QCRL 2610.15675 | INT4 and NVFP4 VLA robot policies | offline RL, progress-based reward | Not language reasoning |
| 8. QDPO 2407.03051 | 4-bit RTN, 7B chat models | preference loss (DPO) toward the 16-bit model | Chat quality, no task reward |

Also opened, not recovery methods:
- 2606.00206: training-free logit penalty on "wait"/"but"-type markers cuts chain-of-thought length 12-23% on 3/4-bit reasoning models. This is the **cheap rival** any RL claim must beat.
- QATFactory 2609.39223 (QAT with RL, NVFP4: +2.7 points over BF16 RL then PTQ), QaRL 2604.07853, QuRL 2602.13953, TRACE 2610.07767: quantization inside RL training, mainly for speed or deployment formats.
- Train-Where 2609.26708 (cites row 1: RL on a collapsed low-bit model needs a distillation cold start). ThinkBit 2610.34886 lists "reinforcement learning after quantization" as future work.
- 2504.20834: memory-light LoRA GRPO variants on Qwen2-1.5B; no weight quantization seen.

Not opened: 2412.01129 (RILQ, 2-bit LoRA compensation), 2609.04108 (order of distillation and RL), 2610.09346 (not reopened here). Search: Hugging Face paper search (16 queries) and arXiv API (about 20; several returned 429 and were not all retried). No citation-graph search.

## What would be new (if it works)
1. RL with codes frozen on a dense 2-bit reasoning model: how much of the gap a tiny trainable state closes, split into termination and correctness.
2. LoRA-only vs scales+norms-only, at equal stored bytes, against a marker/presence penalty and against distillation at equal tokens.
3. The control row 3 did not run (RL on an unlooped low-bit model), here at 2 bits.
Limits: LoRA r16 is about 17.4M 16-bit values on Qwen3-1.7B (computed), about +0.16 bit/weight; report it. Merging it into the weights and requantizing changes the codes. Scoop risk is high.

## Cheapest falsifying experiment (thresholds are proposals; fix them before running)
Start from the public OnQ W2 Qwen3-1.7B checkpoint (in S1: 66 correct of 113 finished, arm partial, biased upward). Not the calibrated start: S1 has it at 0% strict and 98.5% looping, so reward is near zero and row 1 predicts failure.
- **Step 0, no training.** 64 training problems (MATH train, never test) x 8 rollouts at cap 8,192. Plus one penalty baseline on 100 held-out problems. Kill if fewer than 25% of prompts have mixed rewards (GRPO gets no signal), or the penalty alone closes at least half the termination gap to full precision.
- **Step 1.** LoRA r16, GRPO. Reward = correct and closed thinking, plus a small near-cap penalty (row 3 shows both failure directions). Train on problems full precision solves in under about 3k tokens; cap 4,096. Evaluate 100 held-out problems, paired with the start, at cap 8,192. Kill if termination rises under 10 points and the accuracy CI includes 0, or the penalty baseline does as well.
- A null here is weak: it is 800 rollouts against 38,400 in row 3 and at least 16,000 in row 1.

## Token budget (mean length L is an assumption; S1 arms averaged 4.1-4.9k at cap 8,192)
| Stage | Rollouts | L | Generated tokens | Backward tokens (upper bound) |
| --- | --- | --- | --- | --- |
| Step 0 probe | 64 x 8 = 512 | 4.7k | 2.4M (max 4.2M) | 0 |
| Penalty baseline, per setting | 100 x 1 | 4.7k | 0.47M | 0 |
| Step 1: 25 updates x 4 prompts x 8 | 800 | 2.5k | 2.0M (max 3.3M) | 2.0M |
| Eval, per arm | 100 x 1 | 4.7k | 0.47M | 0 |
| Larger follow-up: 100 x 8 x 8 | 6,400 | 4k | 25.6M | 25.6M |

GPU-hours = G / (3600 v_gen) + B / (3600 v_train), in GPU-h; wall time is that divided by the number of GPUs.
- v_gen: measure it. S1 logged 65-130 tok/s per GPU on first passes and 39 overall for the long arms. `fastgen` is not measured on a T4.
- At v_gen = 75 (illustration only): Step 0 = 9 GPU-h, Step 1 generation = 7.4 GPU-h. At 200: 3.3 and 2.8. Speed up decoding first.
- v_train (forward+backward tok/s, checkpointing) is **not** the decoder speed. Time it on 10 sequences before committing.
- Backward: GRPO backpropagates every rollout with non-zero advantage, so B <= G; all-same groups are skipped. Sampling token subsets for the loss does not remove the forward pass. A frozen-start KL term adds one no-grad forward over B.

## Fit on one T4 (computed estimate from the model config, never run)
- Weights: about 1.73B linear weights. Dequantized fp16 about 3.5 GB + tied embedding 0.6 GB. Packed 2-bit would be about 1.1 GB total but needs a kernel.
- LoRA r16 with Adam in fp32: about 0.2 GB.
- Generation: KV cache about 115 KB per token (fp16), so 8 rollouts x 8k = about 7.5 GB. Fits; 16 x 8k is too tight.
- Backward: batch 1-2 at 4-8k tokens with gradient checkpointing; saved layer inputs about 1 GB at 8k; logits about 2.5 GB at fp16 (chunk them). Fits.
- T4 has no bf16: fp16 with loss scaling, SDPA attention. Watch for loss overflow and for sampler/trainer log-prob mismatch.
