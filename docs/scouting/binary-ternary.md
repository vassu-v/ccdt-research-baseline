# Scouting report: 1-bit, binary and ternary networks and LLMs

Search date: 2026-12-23. Scout: sub-area "binary / ternary NNs and LLMs" (BitNet family, ternary QAT, 1-bit PTQ, STE problems, flip dynamics, ternary scaling laws, binary attention).

## Search boundary and method (read this first)

- Tools: WebSearch (about 28 queries) and WebFetch (about 45 pages opened). Shell access to arXiv, OpenAlex and Semantic Scholar APIs was blocked, so the skill scripts that call those APIs (`search_sources.py`, `verify_citations.py`, `search_log.py`) were not run. The search was web-index based, not a database search.
- Citation rule followed: every paper cited with a claim below was opened with WebFetch (arXiv abs/html/pdf page, proceedings page, ACL Anthology PDF or Hugging Face model card). Papers named but not opened are marked **(not opened)** and carry no claim beyond their existence in another paper's text.
- Several summaries came from stored copies of pages that were cut off around 100k characters. Where a limitations section was in the cut-off part, that is said below.
- "Not found" always means "not found in the searches logged here". It does not mean nothing exists. A 2026 preprint I did not hit could still scoop any candidate. Run a fresh check right before you commit.
- Not covered: Chinese-language venues, OpenReview submissions under review that are not on arXiv, patents, and code-only releases.

## 1. Landscape: key 2024-2026 papers (all opened)

| # | Paper | What it does | Known weakness or open end |
|---|---|---|---|
| 1 | BitNet b1.58 2B4T Technical Report, [arXiv 2504.12285](https://arxiv.org/html/2504.12285v1) | First open native ternary LLM (2B params, 4T tokens): absmean ternary weights, 8-bit activations, subln, squared ReLU, two-stage LR **and** two-stage weight decay (cosine to 0.1, then WD = 0 in the cooldown). bf16 master weights released ([HF card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)) | The two-stage LR/WD recipe is justified only by intuition. The authors list RL (PPO/GRPO), longer context and "theoretical analysis of why 1-bit training works" as future work |
| 2 | BitNet v2, [arXiv 2504.18415](https://arxiv.org/html/2504.18415v2) | H-BitLinear: Hadamard before activation quantization gives native 4-bit activations, plus 3-4-bit KV | Trails b1.58 at 400M-1.3B. No sub-4-bit activations, no real hardware speedups |
| 3 | BitNet Distillation (BitDistill), [arXiv 2510.13998](https://arxiv.org/html/2510.13998v1) | Turns pretrained Qwen3 0.6-4B into task-specific 1.58-bit models: SubLN, about 10B-token continued pretraining, logit and attention-relation distillation | Needs 10B tokens per model plus a teacher. Classification and summarization only. The direct-QAT gap grows with size |
| 4 | ParetoQ (NeurIPS 2025), [arXiv 2502.02631](https://arxiv.org/html/2502.02631v2) | Unified 1/1.58/2/3/4-bit QAT. Proposes the "compensation vs reconstruction" transition between 2 and 3 bits, the SEQ quantizer, and a 90/10 FP/QAT budget split | Their reconstruction explanation is labelled a hypothesis. Binary loses badly. Hardware results preliminary |
| 5 | Tequila (ICLR 2026), [arXiv 2509.23809](https://arxiv.org/html/2509.23809v2) | Names **deadzone trapping**: zero-quantized weights get noisy STE gradients and oscillate at the boundary. Reactivates them as a fused bias λ·w. Llama-3.2-1B/3B, 10B tokens | Fixed λ. No study of why weights get trapped in the first place (optimizer, weight decay). No separate limitations section |
| 6 | HESTIA (NeurIPS 2026), [arXiv 2601.20745](https://arxiv.org/pdf/2601.20745) | Replaces hard rounding and STE with a softmax relaxation and per-tensor temperature annealing driven by the Hessian trace. Beats Tequila: 1B 0.547 vs 0.519, 3B 0.601 vs 0.576 | Hessian part adds only +0.33% at 3B. Baseline numbers copied from papers, not re-run. Weight-only |
| 7 | Spectra 1.1, [arXiv 2506.23025](https://arxiv.org/html/2506.23025v1) | Ternary scaling law L(N,D) fit from 99M to 1.1B params. Finds TriLMs gain more from data than from params. 1.2T-token models; TQ1/TQ2 packing; TriRun kernels | Law fit only up to 1.1B params / 150B tokens. Recipe fixed, so optimizer and schedule effects are not part of the law |
| 8 | Continual QA pre-training 16-bit to 1.58-bit, [arXiv 2502.11895](https://arxiv.org/pdf/2502.11895) | Switch to ternary after about 20-40% of the data. Keeping the optimizer state softens the switch spike | One 1B OLMo config. LR and WD not studied |
| 9 | Sparse-BitNet (MSR, 2026), [arXiv 2603.05168](https://arxiv.org/html/2603.05168v1) | Ternary models tolerate N:M sparsity much better than BF16. Dual STE; 6:8 kernel | Ternary zeros are unstructured, so they don't speed anything up by themselves. Qwen2.5 0.5-3B only |
| 10 | QuEST, [arXiv 2502.05003](https://arxiv.org/html/2502.05003v2) | Stable QAT down to W1A1: Hadamard, Gaussian MSE grid, trust-gradient mask. Argues INT4 is Pareto-optimal | 1-bit needs an extra heuristic. Pretraining up to 1.6B on C4 |
| 11 | CAGE, [arXiv 2510.18784](https://arxiv.org/html/2510.18784v1) | Adds a curvature-aware correction to the STE gradient (λ(x−Q(x))). W4A4 / MXFP4 | Not tested at ternary or 1-bit (listed as future work). Small gains |
| 12 | StableQAT, [arXiv 2601.19320](https://arxiv.org/pdf/2601.19320) and JacQuant, [arXiv 2605.25469](https://arxiv.org/abs/2605.25469) | Swap STE for a Fourier surrogate (StableQAT) or a learned Jacobian surrogate (JacQuant), at 2 bits and below | Neither analyzes weight decay, effective LR or flip dynamics |
| 13 | Error Diffusion (NeurIPS 2026), [arXiv 2610.34566](https://arxiv.org/pdf/2610.34566) | Binary weights trained without latent FP weights: sign bit plus 2-8-bit dithered residual. Threshold alignment matters | Up to 19M binary-core params, loss only. Flip-rate rule measured, not derived |
| 14 | Ternary Backpropagation (TBP), [alphaXiv page](https://www.alphaxiv.org/abs/2611.ternary-backpropagation-language-model-finetuning.pdf) | Trains ternary weights with vote counters, no master weights. Fine-tunes BitNet 2B4T | Worse than LoRA. With a fixed flip rate the gains **peak and then decay**. The validation-driven flip controller did poorly |
| 15 | ARB-LLM, [arXiv 2410.03129](https://arxiv.org/html/2410.03129v3) | 1-bit PTQ with alternating refined binarization (about 1.06-1.11 bits). Main baseline over BiLLM / PB-LLM | Calibration-heavy. LLaMA-3 still degrades a lot |
| 16 | HBLLM, [arXiv 2512.00862](https://arxiv.org/pdf/2512.00862v2) | Haar-wavelet 1-bit PTQ with frequency-aware grouping | Dense models only. Effective bits higher than BiLLM's |
| 17 | NanoQuant, [arXiv 2602.06694](https://arxiv.org/html/2602.06694v1) | Sub-1-bit PTQ through low-rank binary factorization (LB-ADMM) | Loses to HBLLM and ARB on several models. Points out that other "1-bit" PTQ really stores 2-4 bits per weight |
| 18 | Geometry-preserving binary PTQ, [arXiv 2512.21651](https://www.arxiv.org/pdf/2512.21651) | Aligns outputs to true FP targets under a token-geometry constraint | Applied to the last FC layer only. PTB ppl still about 249 on LLaMA-2-7B |
| 19 | PTQTP, [arXiv 2509.16989](https://arxiv.org/html/2509.16989v3) / PT2-LLM, [arXiv 2510.03267](https://arxiv.org/html/2510.03267v2) / TWLA, [arXiv 2606.13054](https://arxiv.org/html/2606.13054) | Ternary PTQ: two trit-planes (about 4 effective bits), asymmetric ternary with grid alignment, and W1.58A4 with Kronecker rotations | Small models degrade unevenly (Qwen3-1.7B). Storage claims often exceed 1.58 bits |
| 20 | LBLLM (ACL 2026), [arXiv 2604.19167](https://arxiv.org/html/2604.19167v1) | W(1+1)A4 binarization: PTQ init, then weight QAT, then activation refinement, on one GPU with about 0.016B tokens | LLaMA-3-8B ppl 17.6. Joint training diverged |
| 21 | Low-Rank Ternary Adaptation, [arXiv 2608.24469](https://arxiv.org/html/2608.24469) | Strictly ternary PEFT: multiplicative Kronecker ternary mask, merged model stays ternary. Tested on BitNet 2B4T and Falcon-E | Its stated limitation is **"zero-locking"**: it cannot reactivate weights that are already zero |
| 22 | TerMeZO, [arXiv 2609.33548](https://arxiv.org/pdf/2609.33548) | Zeroth-order fine-tuning of BitNet / Falcon-E on latent weights near the ternary thresholds. RL appears only as an ES appendix | ZO only. Mask fixed from the pretrained model |
| 23 | Geometric sign-magnitude analysis, [arXiv 2605.18933](https://arxiv.org/html/2605.18933v1) | Theory: in a ReLU+RMSNorm block, sign flips do about 2.75x more transverse damage than magnitude errors. Outlier columns carry about 10x leverage | Static. Not about training. Does not model ternary zeros |
| 24 | Scheduling Weight Transitions (TR scheduling, ICCV 2025), [arXiv 2404.19248](https://arxiv.org/html/2404.19248v4) | Schedules a target **transition (flip) rate** instead of an LR. A transition-adaptive LR keeps the flip rate on target | CNNs and ViTs only, 1-4 bits. **No ternary, no language models** |
| 25 | 1-Bit Wonder, [arXiv 2602.15563](https://arxiv.org/html/2602.15563) | k-means QAT. At a fixed memory budget, 1-bit weights give the best generative results (31B 1-bit models) | Limitations section in the cut-off part of the page, not read |

Other key papers seen only cited or listed, **(not opened)**: BitNet (2310.11453), BitNet b1.58 (2402.17764), BitNet a4.8 (2411.04965), OneBit, BiLLM, PB-LLM, STBLLM, TernaryLLM (2406.07177), Spectra v1 (2407.12327), Falcon-E, BitCPM4, BinaryAttention (CVPR 2026).

Main trends: (i) ternary QAT **from pretrained** checkpoints (Tequila, HESTIA, ParetoQ, BitDistill) is the hottest track, led by groups at Microsoft Research (BitNet), Meta (ParetoQ), the Tequila and HESTIA authors, and IST Austria-style QAT groups (QuEST, CAGE). (ii) STE replacements are crowded. (iii) 1-bit PTQ is crowded and keeps moving bits into hidden metadata. (iv) Training dynamics have been studied only piecemeal: the deadzone (Tequila), oscillations ([arXiv 2502.00490](https://arxiv.org/html/2502.00490v2), vision only), flip-rate control (CNNs only) and latent-free optimizers (tiny scale). (v) Fine-tuning and RL of **native** ternary models (BitNet 2B4T, Falcon-E) is just opening.

## 2. Candidate topics

Ideation followed the research-ideation and hypothesis-generation skills: 12 raw candidates, cut to 4 live ones and 2 scored "killed" controls. Scores come from the skill's `evaluate_matrix.py`. Criteria and weights: novelty 0.30, feasibility 0.25, impact 0.25, scoop risk 0.20 (lower is better). Ratings are my judgments, not measurements.

| Idea | Score (0-100) | Input-uncertainty interval | Rank under ±10% weight changes |
|---|---|---|---|
| C1 Flip-equilibrium ternary training | **70.0** | 51-88 | 1 |
| C3 First-order RL on native ternary LLMs | 58.8 | 34-76 | 2 |
| C2 Zero-unlocking strictly-ternary PEFT | 51.3 | 44-70 | 3 |
| C4 Leverage-aware ternary QAT | 48.8 | 31-61 | 4 |
| K2 True-1-bit PTQ (control) | 38.8 | 25-50 | 5 |
| K1 Deadzone relaxation (control) | 25.0 | 19-50 | 6 |

All novelty statements below are "relative to the logged search", per the novelty-prior-art-check skill. That skill's API scripts could not run, so its overlap matrices were built by hand from opened abstracts and pages.

---

### C1. Flip-equilibrium ternary training: weight decay and LR are a hidden flip-rate controller in BitNet, so control the flip rate directly

**(a) Gap, with evidence.**
- In absmean ternary quantization (BitNet b1.58, 2B4T), the ternary code round(W/mean|W|) is **scale-invariant** in the latent weights. Only the per-tensor scale γ = mean|W| carries magnitude, and it enters as a single output gain.
- So the code, which is what the model actually computes with, depends only on the direction of W. How often codes flip is then governed by the angular update, roughly η·‖update‖/‖W‖. Weight decay shrinks ‖W‖ and so raises the flip rate. Removing weight decay lets ‖W‖ grow and lowers it.
- This is the same mechanism as "rotational equilibrium" in normalized networks ([Kosson et al., ICML 2024](https://proceedings.mlr.press/v235/kosson24a.html); abstract only opened). Nobody in my search has applied it to quantized codes. *This derivation is mine and still has to be checked.*
- Evidence that this matters and is unexplained:
  - 2B4T hand-designs two-stage LR **and** WD (WD = 0 in the cooldown), with only intuitive reasons, and lists a theory of 1-bit training as future work ([2504.12285](https://arxiv.org/html/2504.12285v1)).
  - BitNet Reloaded found the weight-decay and LR findings mixed and unexplained ([2407.09527](https://arxiv.org/html/2407.09527v1)).
  - Tequila shows weights trapped at the deadzone boundary ([2509.23809](https://arxiv.org/html/2509.23809v2)).
  - TBP finds fixed flip rates give gains that peak and then decay.
  - TR scheduling shows that controlling the flip rate helps most at low bit-widths, but only on CNNs and ViTs ([2404.19248](https://arxiv.org/html/2404.19248v4)).

**(b) Closest work, and what each does not do.**

| Prior work | Problem | Method | Setting | Claim | What it lacks vs C1 |
|---|---|---|---|---|---|
| TR scheduling [2404.19248](https://arxiv.org/html/2404.19248v4) | partial | same family (flip-rate control) | different (CNN/ViT, 1-4 bit, no ternary, no LM) | partial | No ternary, no LLMs, no link to weight decay or scale invariance, no zero-aware transitions |
| Tequila [2509.23809](https://arxiv.org/html/2509.23809v2) | partial (deadzone) | different (bias reactivation) | same (ternary LLM QAT) | partial | Treats the symptom, not the optimizer cause. Fixed λ |
| HESTIA [2601.20745](https://arxiv.org/pdf/2601.20745) | partial | different (soft relaxation + annealing) | same | partial | No flip-rate or weight-decay analysis |
| Rotational equilibrium [Kosson 2024](https://proceedings.mlr.press/v235/kosson24a.html) | partial | partial (WD sets angular update) | different (FP nets) | different | No quantization |
| 16-to-1.58 transition [2502.11895](https://arxiv.org/pdf/2502.11895) | partial | different | same | different | LR and WD held fixed |

Verdict: **partially novel**, confidence low-medium. The core claim (scale-invariant ternary code, so WD and LR set the flip rate, so a flip-rate-controlled optimizer) was not found.

**(c) Proposed method: "FlipEq".**
1. Reparameterize each latent row (or tensor) as W = g·V/‖V‖. g is a learned FP gain that takes over γ's role. V is the latent direction. The ternary code depends on V/‖V‖ only.
2. Update V with normalized (rotational) steps, so the angular step per row is set explicitly. Weight decay on V becomes unnecessary.
3. Add a flip-rate controller. Keep an EMA of each layer's per-step code-change fraction, split by transition type: 0→±1 (activation), ±1→0 (deactivation), sign. Each layer's angular step is scaled to track a scheduled target (warmup, then plateau, then cosine to near zero). This replaces the hand-made two-stage LR/WD.
4. Zero-aware variant: give the 0→±1 transition its own target. This attacks deadzone trapping at the source, rather than with Tequila's bias.

Hypotheses and discriminating predictions:
- **H1.** In standard BitNet training, the per-layer flip rate is predicted by angular update size, R² > 0.8 across WD/LR configurations. **Falsified if** flip rates track raw η or Adam update size, not η/‖W‖.
- **H2.** The 2B4T stage-2 "WD = 0" step cuts the flip rate sharply, and the loss drop at cooldown lines up with it. A rival explanation, "the cooldown helps only through LR", predicts no WD-specific effect. Test with an LR-only cooldown vs an LR+WD cooldown.
- **H3.** At equal tokens, FlipEq matches or beats the best tuned LR×WD grid with **one** schedule, and transfers across model sizes without retuning.

**(d) Why it could beat baselines.** It turns two coupled hyperparameters into one interpretable control target that transfers across sizes, and it attacks deadzone trapping at the optimizer level. Baselines:
- From scratch: BitNet b1.58 recipe (AdamW, two-stage LR/WD), a tuned LR×WD grid, and TR scheduling ported to ternary.
- QAT from pretrained: Tequila, HESTIA (where reproducible), ParetoQ-SEQ, plain absmean STE.

Metrics: validation loss or perplexity at equal tokens, zero-shot average (ARC-e/c, HellaSwag, PIQA, WinoGrande), size of the hyperparameter sweep needed, and flip-rate and zero-fraction traces.

**(e) Compute.** Rough estimates, assuming about 40% MFU:
- From scratch: Llama-style ternary models of 60M, 125M and 350M on FineWeb-Edu.
  - 125M × 1B tokens is about 6·N·D = 7.5e17 FLOPs, roughly 1.5-2 h on an A100 or roughly 3-4 h on a 4090. A full 8-9 h run gets 125M to about 2.5-4B tokens.
  - A free T4 is about 5x slower: use it only for 30-60M models and diagnostics.
- QAT from pretrained (to compare with Tequila and HESTIA): SmolLM2-360M or Qwen2.5-0.5B on about 1B tokens, roughly 6-8 h on an A100.
- Replicating the 10B-token Llama-3.2-1B setting of Tequila and HESTIA does **not** fit a single GPU in 8-9 h. You would compare at your own smaller scale, re-running their method yourself (Tequila is a few lines of code).

**(f) Scoop risk: medium.**
- Microsoft's BitNet team owns the recipe and named a theory of 1-bit training as future work.
- The TR-scheduling authors could port their method to LLMs.
- The Tequila and HESTIA groups are iterating on ternary QAT.
- The specific scale-invariance plus weight-decay angle was not found.

**(g) Venue.** ICML / NeurIPS / ICLR main only if H1 and H2 hold, there is a clean theory section, and results reach about 1B scale (a rented A100 for a few nights). Otherwise TMLR, or the ES-FoMo / WANT / ENLSP workshops, as an analysis paper with a working controller.

---

### C3. First-order RL (GRPO) directly on native ternary LLMs: "flip starvation"

**(a) Gap, with evidence.**
- BitNet 2B4T stops at SFT+DPO and names PPO/GRPO as future work ([2504.12285](https://arxiv.org/html/2504.12285v1)).
- BitRL keeps the BitNet backbone **frozen** and trains small FP heads ([2604.24273](https://arxiv.org/pdf/2604.24273)).
- Reasoning-QAT finds that RL alone collapses on 2-3-bit QAT models without a KD cold start. Ternary was not tested ([2601.14888](https://arxiv.org/html/2601.14888v1)).
- TerMeZO does RL only as a zeroth-order ES appendix ([2609.33548](https://arxiv.org/pdf/2609.33548)).
- A blog post (not peer-reviewed) reports that ternary-aware cold-start GRPO with STE scored 0% held-out on Countdown, while ternarizing FP16 GRPO deltas afterwards worked ([pocoo blog](https://pocoo.vaked.dev/posts/2026-11-27-omnispherepop-hadamard-ternary-grpo-rlvr)). Treat this as an anecdote only.
- RL updates only 5-30% of parameters, with small, in-distribution changes ([2505.11711](https://arxiv.org/html/2505.11711v2)).
- Hypothesis: with latent master weights and STE, most of RL's small updates never cross a ternary threshold. The deployed policy then barely changes ("flip starvation"), and the gains, if any, come from FP parts (norms, embeddings, scales).

**(b) Closest work.**
- BitRL: frozen backbone.
- TerMeZO: ZO, not policy-gradient.
- TBP: perplexity fine-tuning, no RL.
- Reasoning-QAT: 2-3-bit, not ternary.
- Low-Rank Ternary Adaptation: SFT only.

None measures flips under RL, and none proposes an RL method for native ternary weights. Verdict: **partially novel**, confidence low. RL on ternary models is an obvious next step for many groups.

**(c) Method idea: "stochastic-ternary policy optimization".**
- During rollouts and the policy-gradient pass, sample each weight's ternary code stochastically from its latent position. Probabilities are linear in the distance to the thresholds, so the expected weight is a smooth function of the latent.
- Small latent updates then change the policy distribution smoothly, and the score-function gradient stays correct for the sampled policy.
- Anneal the sampling temperature to deterministic rounding, so the final model is a normal ternary model.
- Cheaper variant: a per-layer flip-rate floor (borrowed from C1) during RL.
- Ablations: scale-only RL (train only the FP scales and norms); TerMeZO-style mask on near-threshold latents; ternarizing FP16 GRPO deltas afterwards (the blog's recipe, as a strong baseline).

**(d) Why it could win, and baselines.**
- Baselines: deterministic STE-GRPO; scale/norm-only GRPO; TerMeZO-ES; post-hoc ternarized FP-GRPO deltas; FP LoRA-GRPO, as an upper reference that breaks ternary-ness.
- Metrics: GSM8K / MATH-500 / Countdown accuracy; flips per step by layer; reward curves; KL to the base model.
- Falsifiable prediction: deterministic STE-GRPO shows near-zero code changes in most layers while the reward plateaus. The stochastic variant shows code changes concentrated in the layers RL usually touches, and higher held-out accuracy.
- Kill condition: if STE-GRPO already flips enough weights and matches FP-LoRA, the gap isn't there.

**(e) Compute.**
- BitNet 2B4T bf16 master weights (MIT license) for latent-weight training.
- Full-latent GRPO with 8-bit Adam and gradient checkpointing fits one A100-80GB. Rollout generation through fake-quant bf16 is the bottleneck: expect about 100-300 GRPO steps in 8-9 h on Countdown or GSM8K subsets.
- A 24 GB GPU needs Falcon-E-1B **(not opened; check that latent weights are released)** or a LoRA-free scale-only variant.
- Free T4: diagnostics only (flip counting on short runs).

**(f) Scoop risk: medium-high.** Microsoft names RL as their next step. Many RL groups are looking for cheap reasoning models. The flip-starvation diagnosis itself is fast to publish, so move quickly or lead with the analysis.

**(g) Venue.** NeurIPS / ICLR main if the stochastic policy clearly beats the post-hoc-delta baseline. Otherwise ES-FoMo / ENLSP, or efficient-reasoning workshops.

---

### C2. Zero-unlocking strictly-ternary adapters

**(a) Gap.** Low-Rank Ternary Adaptation keeps merged models strictly ternary with W' = W ⊙ M, where M is a ternary Kronecker matrix. Its stated limitation is "zero-locking": weights that are already zero, about a third of a BitNet model by design, can never be turned on ([2608.24469](https://arxiv.org/html/2608.24469)). LoTA-QAF's additive ternary delta targets integer grids from 2-4-bit GPTQ, not native ternary bases ([2505.18724](https://arxiv.org/html/2505.18724v2)).

**(b) Closest work.**
- Low-Rank Ternary Adaptation: multiplicative only.
- LoTA-QAF: additive on 2-4-bit integer grids, needs clipping on a ternary base.
- TBP: full-rank vote counters, worse than LoRA.
- TerMeZO: zeroth-order.

Verdict: **novel relative to search but incremental**.

**(c) Method.** W' = W ⊙ M + (1 − |W|) ⊙ N, where M and N are separate Kronecker-factored ternary adapters trained through STE proxies. The second term only touches zero entries, so W' stays exactly ternary.
- Option 1: share the Kronecker factors between M and N.
- Option 2: give N a sparsity budget, so the model's zero fraction (and with it N:M friendliness, per Sparse-BitNet) stays under control.

**(d) Baselines and metrics.** Baselines: Low-Rank Ternary Adaptation, requantized QLoRA, TBP, LoTA-QAF ported to ternary. Metrics: Alpaca then zero-shot average, GSM8K exact match, and adapter bits. Prediction: the biggest gains come on GSM8K and other tasks where the paper saw only +1 to +3 points. **Falsified if** zero reactivation adds under 0.5 points.

**(e) Compute.** BitNet 2B4T and Falcon-E-1B/3B fine-tuning on a single 24 GB GPU, at most a few hours per run. The free T4 is enough for the 1B models.

**(f) Scoop risk: medium-high.** It is the obvious fix to a stated limitation, and the original authors (the TU Delft thesis line) may already be extending it.

**(g) Venue.** A workshop paper (ENLSP / ES-FoMo) or a TMLR short paper. On its own it is not a main-track result, so treat it as a quick first publication.

---

### C4. Leverage-aware ternary QAT (weaker)

**(a) Gap.** A sign flip does about 2.75x more damage than a magnitude error, and outlier columns carry about 10x leverage in TinyLlama ([2605.18933](https://arxiv.org/html/2605.18933v1)). Yet ternary QAT treats every latent weight the same.

**(c) Method.** Scale each weight's STE gradient or flip threshold by an online estimate of its column's leverage, so high-leverage weights flip less, especially sign flips.

**(b, f)** This overlaps heavily with saliency-aware PTQ (BiLLM and ARB keep salient columns) and with HESTIA's Hessian-aware schedule. Scoop risk is medium, and the gain is likely small. It is better used as an ablation inside C1.

**(e, g)** Same compute as C1, workshop at best.

## 3. Recommendation

**Best pick: C1 (Flip-equilibrium ternary training).**
- It cracks a real, unexplained part of the established BitNet recipe.
- Its first claim can be falsified in one afternoon on cheap hardware.
- It produces both an analysis result (the hidden flip controller) and a method (FlipEq) that can be checked against Tequila and HESTIA on the same small-scale setup.

**Second pick: C3 (RL on native ternary LLMs).** Higher upside and higher scoop risk. If you want speed, run C2 as a quick workshop paper while C1 trains.

**First concrete experiment (C1, Phase 0: test H1/H2, about 6-8 h total on one 4090 or A100):**
- **Model:** Llama-style decoder of about 125M non-embedding params with BitLinear (absmean ternary weights, 8-bit absmax activations, subln, squared ReLU, no biases). On a T4, use a 30-60M version.
- **Data:** FineWeb-Edu, 1B tokens per run, sequence length 1024.
- **Runs** (all at the same peak LR):
  - (a) AdamW, WD 0.1 constant
  - (b) AdamW, WD 0
  - (c) 2B4T-style two-stage LR + WD (WD → 0 at 50%)
  - (d) two-stage LR only, WD constant
- **Logging, every 50 steps:** per-layer code-change fraction, split into 0→±, ±→0 and sign; ‖W‖ per tensor; mean angular update; zero fraction; validation loss.
- **Tests:**
  - H1: regress per-layer flip rate on η·‖u‖/‖W‖, pooled across (a)-(d).
  - H2: compare (c) with (d) at the cooldown. If (c) shows a flip-rate drop and a loss gain that (d) lacks, the WD effect is real.
- **Runtime:** roughly 1.5-2 h per run on an A100 (about 3-4 h on a 4090), so 4 runs fit in one or two 8-9 h sessions.
- **Go/no-go:** if H1 fails (R² < 0.5), C1's core story is wrong. Pivot to C3.
- **Phase 1:** implement FlipEq. Compare against the best of a 3×3 LR×WD grid at 125M and 350M, then at QAT-from-pretrained on SmolLM2-360M against Tequila and absmean STE.

**First concrete experiment for C3 (about 8 h, A100-80GB):**
- Start from BitNet 2B4T bf16 master weights.
- Run 150 steps of GRPO on Countdown (or a GSM8K subset) with deterministic STE-QAT.
- Log the code-change count per step per layer and the reward.
- Control: the same GRPO on FP LoRA.
- If fewer than about 0.01% of codes change while the reward plateaus, flip starvation is confirmed, and you build the stochastic-ternary variant next.

## 4. Ideas killed, and who already did them

| Idea | Killed by |
|---|---|
| Fix deadzone/zero trapping in ternary QAT with a bias or soft relaxation | Tequila (ICLR 2026, [2509.23809](https://arxiv.org/html/2509.23809v2)); HESTIA (NeurIPS 2026, [2601.20745](https://arxiv.org/pdf/2601.20745)) |
| Replace STE with a smooth, curvature or learned surrogate | CAGE ([2510.18784](https://arxiv.org/html/2510.18784v1)), StableQAT ([2601.19320](https://arxiv.org/pdf/2601.19320)), JacQuant ([2605.25469](https://arxiv.org/abs/2605.25469)), HESTIA |
| Latent-weight-free binary/ternary optimizer | Error Diffusion (NeurIPS 2026, [2610.34566](https://arxiv.org/pdf/2610.34566)); TBP ([alphaXiv](https://www.alphaxiv.org/abs/2611.ternary-backpropagation-language-model-finetuning.pdf)) |
| Better 1-bit PTQ through transforms, grouping or output alignment | HBLLM ([2512.00862](https://arxiv.org/pdf/2512.00862v2)), geometry-preserving PTQ ([2512.21651](https://www.arxiv.org/pdf/2512.21651)), NanoQuant ([2602.06694](https://arxiv.org/html/2602.06694v1)), ARB-LLM ([2410.03129](https://arxiv.org/html/2410.03129v3)). Very crowded |
| Ternary PTQ, incl. low-bit activations | PTQTP ([2509.16989](https://arxiv.org/html/2509.16989v3)), PT2-LLM ([2510.03267](https://arxiv.org/html/2510.03267v2)), TWLA W1.58A4 ([2606.13054](https://arxiv.org/html/2606.13054)) |
| Binary weights with 4-bit activations from a pretrained model | LBLLM (ACL 2026, [2604.19167](https://arxiv.org/html/2604.19167v1)); BitNet v2 natively ([2504.18415](https://arxiv.org/html/2504.18415v2)) |
| W1A1 training | QuEST ([2502.05003](https://arxiv.org/html/2502.05003v2)) |
| Ternary plus N:M sparsity | Sparse-BitNet ([2603.05168](https://arxiv.org/html/2603.05168v1)) |
| When to switch from FP to ternary; FP/QAT budget split | [2502.11895](https://arxiv.org/pdf/2502.11895); ParetoQ ([2502.02631](https://arxiv.org/html/2502.02631v2)) |
| Pretrained LLM to 1.58-bit via extra norms and distillation | BitDistill ([2510.13998](https://arxiv.org/html/2510.13998v1)); Extra RMSNorm ([2505.08823](https://www.arxiv.org/pdf/2505.08823)); progressive 1-bit ([2508.06974](https://arxiv.org/abs/2508.06974)) |
| Ternary scaling laws, or the memory-optimal bit-width | Spectra 1.1 ([2506.23025](https://arxiv.org/html/2506.23025v1)); 1-Bit Wonder ([2602.15563](https://arxiv.org/html/2602.15563)) |
| Binarized keys/queries in attention | Hamming Attention Distillation ([2502.01770](https://arxiv.org/html/2502.01770v1), encoders); H1B-KV 1-bit key sketches in decoder LLMs ([2510.05529](https://arxiv.org/abs/2510.05529v1)) |
| Oscillation as a beneficial regularizer | [2502.00490](https://arxiv.org/html/2502.00490v2) (vision; would be only a port) |
| Frozen-backbone RL with BitNet | BitRL ([2604.24273](https://arxiv.org/pdf/2604.24273)) |
| Fine-tuning only near-threshold latents | TerMeZO ([2609.33548](https://arxiv.org/pdf/2609.33548)); it partly overlaps C3's ablations |

## 5. Skills used

- **literature-review** (`/tmp/skills/research-agent-skills/skills/literature-review/SKILL.md`): search-boundary statement, citing only sources I opened, marking unopened papers, and stating the limits of the search. Its scripts (`search_log.py`, `verify_citations.py`) were **not run**, because the database APIs are blocked here.
- **research-ideation** (`.../research-ideation/SKILL.md`): diverged to 12 candidates and converged to 4 plus 2 controls. Weighted scores were computed with `scripts/scientific-brainstorming/evaluate_matrix.py`; the inputs are kept in `/tmp/scout_bt/`. Every idea was labelled `candidate` with unverified novelty until checked.
- **hypothesis-generation** (`.../hypothesis-generation/SKILL.md`): wrote C1 and C3 as hypotheses (H1-H3, flip starvation) with rival explanations (LR-only cooldown; STE already flips enough) and falsifying outcomes.
- **novelty-prior-art-check** (`.../novelty-prior-art-check/SKILL.md`): split each idea into problem, method, setting and claim; ran at least 6 queries per idea; built a hand-made overlap matrix and verdict with confidence. Its `search_sources.py` and `overlap_matrix.py` were not run because the APIs are blocked, so the verdicts are lower-confidence than the skill intends.

**Not checked:** OpenReview submissions not on arXiv; Semantic Scholar citation snowballing; whether Falcon-E releases latent weights; the cut-off limitations sections of Spectra 1.1, ParetoQ, 1-Bit Wonder and PT2-LLM.
