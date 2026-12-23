# Topic A: Quantization undoes RL

## Question
Reasoning models get much of their skill from RL fine-tuning (GRPO, PPO, RLVR).
RL changes weights by tiny, sparse amounts: one study finds 68.5-96% of weights
effectively unchanged (arXiv 2505.11711). A 4-bit or 3-bit grid step is far
coarser than most of those changes. **Does low-bit post-training quantization
erase the RL update and push the model back toward its pre-RL parent, and is
the damage concentrated at the high-entropy "fork" tokens where RL acts?**

The same mechanism is known for unlearning: 4-bit quantization restores
"unlearned" knowledge (arXiv 2410.16454).

## Hypotheses (falsifiable)
- H1 (weights): delta retention cos(Q(W_RL) - W_parent, W_RL - W_parent) is well
  below 1 at INT4/INT3 g128, and below a random matched-norm delta control.
- H2 (function): reversion index R = KL(q||RL) / [KL(q||RL) + KL(q||parent)]
  on RL-model traces is < 0.5 and lowest at high-entropy positions.
  **Correction (2026-12-23, see FINDINGS.md):** with this R, values < 0.5 mean q is
  closer to the RL model, and pure noise already gives ~0.5, so R cannot show reversion.
  E1 uses delta survival S, reversion coefficient rho and the flip-to-parent share,
  each against a noise-matched control (EXPERIMENTS.md 1.3).
- H3 (behaviour): the quantized RL model's accuracy and CoT length move toward
  the parent's; strongest for length-RL children (e.g. L1-style).

## Method idea (only if H1/H2 hold): Parent-Anchored Quantization (PAQ)
1. Calibration tokens weighted by KL(pi_RL || pi_parent) in the GPTQ Hessian.
2. Rounding / group scale chosen to keep the RL delta's direction
   (activation-weighted delta cosine), cf. DAQ's FP8 version.
3. Optional rank-r compensator fitted under the same weighted Hessian.

## Starting evidence and status
Initial scouting (docs/scouting/adjacent-kv-sparsity.md, candidate C1) found
no paper measuring reversion toward the parent under PTQ. Closest: QuantLRM,
DAQ, AAQ, 2511.15694. This branch's first job is a deeper landscape survey and
a hard gap check.
