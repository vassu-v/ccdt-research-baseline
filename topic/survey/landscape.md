# Topic A landscape survey: quantization x RL-tuned reasoning models

Date: 2026-12-23. Author: topic-A lead agent (Claude). Type: narrative review (not systematic).

## Method and limits

- About 30 WebSearch queries (logged in prose in `topic/FINDINGS.md`, section "Search log") and
  about 40 page opens with WebFetch, plus Hugging Face Hub reads for model cards.
- Shell access to arXiv / OpenAlex / Semantic Scholar APIs is blocked here, so the
  `literature-review` and `citation-verification` scripts (`search_log.py`,
  `verify_citations.py`) were **not run**. Every row below was checked by opening the paper's page
  (arXiv abs/html/pdf, ACL Anthology, OpenReview or a mirror) and reading at least the abstract.
  "opened (scout)" means an earlier scout agent of this project opened it on 2026-12-23
  (see `docs/scouting/adjacent-kv-sparsity.md`); I did not re-open those.
- Several pages were served from a cache ("stored copy"), and long pages were sometimes cut off
  before the conclusion; where a limitation is my own reading rather than the authors' words it
  says so.
- Not searched: Chinese-language venues, patents, very recent (last ~2 weeks) arXiv listings not
  yet indexed by the search engine, OpenReview submissions that web search did not surface.

## 1. Quantization of reasoning models (diagnosis and fixes)

| # | Paper | One line | Stated or evident limitation | Status |
|---|---|---|---|---|
| 1 | [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/html/2504.04823v2) | Benchmark of weight-only, KV and W-A quantization on R1-Distill 1.5B-70B, QwQ, Qwen3; W4 near-lossless on large models, W3 risky, small models lengthen outputs. | Empirical only; no mechanism; no pre-RL reference. | opened (scout) |
| 2 | [Quantization Meets Reasoning (2505.11574, ICLR 2026 submission)](https://arxiv.org/pdf/2505.11574) | AWQ/GPTQ W4A16 on Qwen2.5/LLaMA-3 0.5-7B; step-level error taxonomy; DPO "Silver Bullet" restoration with ~332 examples. | No analysis of fine-tuning or RL deltas; few quantizers; LLM-judge labels. | opened |
| 3 | [Quantization Inflates Reasoning (EMNLP 2026; arXiv 2606.25519)](https://aclanthology.org/2026.emnlp-main.2059.pdf) | Defines CoT Token Inflation Ratio; INT3/INT4 (RTN, GPTQ, AWQ, HQQ, ParoQuant) on Qwen3-4B, Phi-4-14B, Qwen3-30B-A3B; only QAT (DiscQuant) fixes it. | Weight-only; 100-question subsets with greedy decoding; mechanism "descriptive, not causal"; no RL-vs-base comparison. | opened |
| 4 | [Quantized Reasoning Models Think They Need to Think Longer (2606.00206)](https://arxiv.org/html/2606.00206v1) | Per-position KL(BF16 \|\| W3-AWQ) tracks BF16 entropy (Spearman 0.92); damage concentrates on hesitation/branch tokens; logit penalty on 50 markers. | Compares quantized vs own BF16 only, never vs pre-RL parent; "not a complete causal explanation". | opened |
| 5 | [Does Three-Bit Quantization Make Reasoning Models Think Longer? (2612.01177v2; v1 was titled QWER)](https://arxiv.org/abs/2612.01177v2) | v2: on Qwen3-4B-Thinking with 3-bit GPTQ, WikiText instead of self-trace calibration makes solved MATH-500 problems about twice as long; decoding rule shows no detected effect. The KL(BF16 \|\| W3)-weighted Hessian (v1's method) remains only as exploratory control W3-cl. v1: -22.5 AIME25 points; KL weighting cut holdout KL by about 7%. | Confirmatory claim is one checkpoint, one quantizer; self traces still inflated R1-8B (exploratory); no parent/delta analysis. | opened (v1 and v2, partial) |
| 6 | [RECAP (2610.15259)](https://arxiv.org/pdf/2610.15259) | PTQ calibration on self-generated FP trajectories plus KV read-geometry loss; W4A4KV4 on R1-1.5B/7B, Qwen3-4B. | Mechanism not isolated; FP statistics not updated. | opened (scout) |
| 7 | [How Compression Breaks Long CoT (2612.11997)](https://arxiv.org/pdf/2612.11997) | Pre-registered taxonomy (collapse, dilation, non-termination) over RTN/GPTQ/AWQ/GGUF/Wanda/SparseGPT. | States the internal cause is unidentified. | opened (scout) |
| 8 | [Evaluating Safety and Skill of LRMs Under Compute Constraints (2509.18382)](https://arxiv.org/html/2509.18382v1) | Quantizes the length-RL model L1 (GPTQ INT8/INT4); INT4 drops skill on GPQA/LSAT/AIME and safe@1 40% -> 10% at 512 tokens. | Single greedy runs, 30 AIME / 60 StrongReject items, no error bars, GPTQ only; no comparison with the pre-RL parent. | opened |
| 9 | [Impact of Quantization on LRM RL (2511.15694)](https://arxiv.org/html/2511.15694v1) | GRPO on Qwen3 0.6-8B; PTQ after RL keeps reward above base but loses part of the RL gain (my estimate from their Table 1: ~39% retained at 0.6B, ~88% at 8B); quantizing during RL hurts. | No quantized-base control, no weight-delta or reversion analysis, reward includes a format bonus, no seeds/variance. | opened |
| 10 | [QAD for NVFP4 (2601.20088, NVIDIA)](https://arxiv.org/html/2601.20088v1) | KL distillation from the BF16 teacher recovers NVFP4 accuracy; says QAT "can break the capabilities learned during RL training", QAD fixes it. | No comparison of RL-heavy vs SFT-heavy fragility (their SFT-heavy model actually drops more under PTQ). | opened |
| 11 | [QeRL (2510.11696)](https://arxiv.org/html/2510.11696v1) | NVFP4 + LoRA RL; claims "quantization inherently increases the sampling entropy", which helps exploration. | Qwen2.5 + math only (visible text). Relevant here as evidence that quantization noise raises entropy on its own, a confound for any "reversion" claim. | opened |

## 2. Delta-aware, fine-tune-aware and parent-referenced compression

| # | Paper | One line | Stated or evident limitation | Status |
|---|---|---|---|---|
| 12 | [DAQ: Delta-Aware Quantization (2603.22324)](https://arxiv.org/html/2603.22324v1) | Data-free per-tensor scale search maximizing sign or cosine preservation of the post-training delta; FP8 E4M3; DeepSeek-V3 with a toy stylized-dialogue SFT. | Authors: "limited to FP8 (E4M3) ... single model"; INT4/INT3 and math reasoning listed as future work; no RL. | opened |
| 13 | [QuantLRM (2602.02581)](https://arxiv.org/html/2602.02581v1) | Maps per-weight fine-tuning updates (SFT/DPO/RL) through a quadratic to channel importance inside AWQ-style scaling; largest 3-bit gain on Olmo-3-7B-Think (RL) 63.2 vs AWQ 56.2. | No measurement of delta survival or reversion; no 4-bit gain (AWQ slightly better on R1-Llama-70B); no limitations section; no fork/entropy analysis. | opened |
| 14 | [Alignment-Aware Quantization, AAQ (2511.07842)](https://arxiv.org/html/2511.07842v3) | Contrastive PTQ loss pulling toward the aligned model and away from the pre-aligned one on top-diff tokens; W4A4 safety. | Safety only, W4A4 with rotation, no reasoning or length. | opened (scout) |
| 15 | [BitDelta (2402.10193)](https://arxiv.org/html/2402.10193) | Fine-tune delta compressed to sign bits plus distilled per-matrix scale; covers SFT and RLHF fine-tunes of Llama-2/Mistral. | Compresses the delta, keeps a high-precision base (different deployment setting); lossy for alignment (appendix). | opened |
| 16 | [Delta-CoMe (2406.08903)](https://arxiv.org/html/2406.08903v3) | Mixed-precision delta compression by singular value; math (WizardMath), code, chat, VLM deltas; long-tail singular values. | Delta-only setting; basic kernel. | opened |
| 17 | [DeltaZip (2312.05215)](https://arxiv.org/html/2312.05215v3) | Multi-tenant serving: 2:4 sparsity + SparseGPT/GPTQ-style quantization of deltas; fine-tuning changes are small. | Serving system; needs base in high precision. | opened |
| 18 | [Quantized Delta Weight Is Safety Keeper (2411.19530)](https://arxiv.org/html/2411.19530v1) | 1-bit delta compression analysed for safety. | Delta-only, safety. | opened (scout) |

## 3. Token weighting and output-KL objectives in PTQ (prior art for PAQ step 1)

| # | Paper | One line | Stated or evident limitation | Status |
|---|---|---|---|---|
| 19 | [RSQ (2503.01820)](https://arxiv.org/html/2503.01820v1) | Scales token features by attention-concentration importance before GPTQ, i.e. H = 2 X R^2 X^T. | Importance from attention only; tuned on LLaMA3-8B WikiText-2; no fine-tune reference. | opened |
| 20 | [YAQA: Model-Preserving Adaptive Rounding (2505.22988)](https://arxiv.org/html/2505.22988v3) | Rounds against a Kronecker-factored Hessian of full-model KL to the original model; ~30% lower KL than LDLQ/GPTQ. | 20-30 GPU-h Hessian collection for 10B; reference is the model itself, not a parent. | opened |
| 21 | [G2PTQ (2609.31009)](https://arxiv.org/html/2609.31009v1) | First- plus second-order compensation with block-wise KL-to-FP supervision. | Reference is the FP model; no fine-tune awareness. | opened |
| 22 | [OBC-Prune (2609.17890)](https://arxiv.org/pdf/2609.17890) | Token-weighted calibration from correct/incorrect rollouts for pruning reasoning models. | Pruning, not quantization. | opened (scout) |

## 4. Quantization undoing fine-tuning, unlearning, safety or alignment

| # | Paper | One line | Stated or evident limitation | Status |
|---|---|---|---|---|
| 23 | [Catastrophic Failure of LLM Unlearning via Quantization (2410.16454, ICLR 2025)](https://arxiv.org/html/2410.16454v3) | 4-bit RTN/GPTQ/AWQ brings back ~83% of forgotten knowledge (21% at full precision); 8-bit does not; explanation: small updates map to the same quantized values; fix: larger LR + saliency. | Fix hurts utility, hyperparameter-sensitive; the "same bucket" explanation is argued, not measured per weight. | opened |
| 24 | [Quantization-Robust Unlearning via LoRA (2602.13151)](https://arxiv.org/html/2602.13151v1) | Concentrating the unlearning update in merged LoRA makes it survive Int4 RTN ("quantization masking"). | Llama-2-7B, RTN only; reversion claim leans on 2410.16454; weight-change vs step size not measured. | opened |
| 25 | [Quantization Undoes Alignment: Bias Emergence (2605.15208)](https://arxiv.org/pdf/2605.15208) | MLX weight-only 8/6/4/3-bit on 3 instruct models; at 3-bit 6-21% of unbiased BBQ items turn stereotyped. | No base/parent model tested ("reversion to pretraining priors" is untested); MLX only; no weight-delta analysis. | opened |
| 26 | [Audit at the Precision You Deploy (2611.00665)](https://arxiv.org/pdf/2611.00665) | A subliminally fine-tuned preference in Qwen2.5-7B-Instruct is amplified by 4-bit HQQ and suppressed by 4-bit NF4; **both keep >99% of the fine-tuning delta "along its original direction"**; shuffling rounding errors within groups swings the effect 0.2-1.6x. | One model, one trait, first-token probabilities only, two seeds. Key counter-evidence: behavior moves without weight-level delta erasure. | opened |
| 27 | [Impact of Quantization Methods on Safety (2502.15799)](https://arxiv.org/pdf/2502.15799) | AWQ, QUIK, AQLM, QUIP# at 4/2 bit on LLaMA-3.1-8B-Instruct and Mistral; best 4-bit method is model-dependent. | No pre-alignment base checkpoint. | opened |
| 28 | [Q-realign (2601.08089)](https://arxiv.org/html/2601.08089v1) | Uses an OmniQuant-based PTQ objective to restore safety lost to benign fine-tuning. | Up to 9B; quantization-only effect not isolated. | opened |
| 29 | [Exploiting LLM Quantization (2405.18137, NeurIPS 2024)](https://arxiv.org/pdf/2405.18137) | PGD inside quantization-preserving intervals yields a benign FP model whose LLM.int8/NF4/FP4 version is malicious. | Zero-shot quantizers only, not GPTQ/AWQ. Shows FP behavior can change while the quantized model stays fixed: the mirror image of our question. | opened |

## 5. What RL changes in the weights and in the outputs

| # | Paper | One line | Stated or evident limitation | Status |
|---|---|---|---|---|
| 30 | [RL Finetunes Small Subnetworks (2505.11711)](https://arxiv.org/html/2505.11711) | 68.5-96% of parameters unchanged after RL; updates sparse but nearly full rank. | Sparsity is precision-threshold dependent. | opened (scout) |
| 31 | [RL Fine-Tunes a Sparse Subnetwork (2507.17107)](https://arxiv.org/html/2507.17107v1) | 5-30% of parameters updated, spread across all layers, nearly full rank; overlap across seeds above chance. | Threshold-dependent; internal inconsistencies and citation problems noted. | opened |
| 32 | [The Path Not Taken: RLVR Learns Off the Principals (2511.08567, NeurIPS 2026)](https://www.arxiv.org/pdf/2511.08567) | RLVR avoids principal weights, prefers low-magnitude weights, barely rotates top singular subspaces; 36-92% unchanged under a bf16 probe vs 0.6-18.8% for SFT; apparent sparsity is partly sub-ULP bf16 rounding. | Curvature proxied, main analysis on DS-Qwen-1.5B. Directly relevant: RL deltas sit on small weights, where uniform INT grids are coarsest relative to the weight. | opened |
| 33 | [RL's Razor (2509.04259, ICLR 2026)](https://arxiv.org/abs/2509.04259) | On-policy RL finds small-KL-to-base solutions; forgetting tracks KL shift. | (Abstract-level read.) | opened |
| 34 | [Beyond the 80/20 Rule (2506.01939)](https://arxiv.org/abs/2506.01939) | RLVR mainly acts on the ~20% high-entropy "fork" tokens. | - | opened (scout) |
| 35 | [What RL Brings to Reasoning (2610.24663)](https://arxiv.org/pdf/2610.24663) | Using the RL model's token only where its greedy choice differs from the base (~4% of tokens) recovers 90.5% of the pass@1 gain on Qwen3-4B; base entropy predicts high-KL positions (AUROC ~0.95). | 120 AIME problems, wide CIs, diagnostic only. Gives our "disagreement positions" metric. | opened |
| 36 | [Separating Base-Model and RL Contributions (2612.00364)](https://arxiv.org/html/2612.00364) | Random weight changes of GRPO's size also change outputs mostly where the base is uncertain; RL decides which token. | Small models (1-7B). Supports our matched-random-perturbation control. | opened |
| 37 | [L1: Controlling How Long a Reasoning Model Thinks (2503.04697)](https://arxiv.org/html/2503.04697v2) | LCPO (GRPO) length-control RL; base model is DeepScaleR-1.5B-Preview; L1-Max = L1-Exact + 120 steps; 4K training context. | Does not report base vs L1 average lengths on MATH/AIME. | opened |

## 6. Synthesis: what the field knows, and where the hole is

1. **Quantized reasoning models are damaged mostly at high-entropy positions** (rows 4, 5, 7) and
   often get longer (rows 1, 3), although not always (row 5 finds no length change at 3-bit on
   Qwen3-4B-Thinking).
2. **RL updates are small, sparse-looking, sit on low-magnitude weights and act on few
   decisions** (rows 30-36). This is the reason to suspect they are fragile under a coarse grid.
3. **Small updates can be lost to quantization** for unlearning (rows 23-24) and partly for
   bias/safety (rows 25, 8), but the only paper that measured the delta itself (row 26) found it
   >99% preserved in direction at 4-bit while behavior still moved, in either direction depending
   on how rounding errors were arranged. So "erasure" and "large behavioral shift" are different
   things, and no paper has separated them for RL-tuned reasoning models.
4. **Using the fine-tuning delta or the parent model inside a quantizer is no longer new**
   (rows 12-14): QuantLRM (delta -> AWQ channel importance, 3-bit), DAQ (delta-cosine scale search,
   FP8), AAQ (parent-contrastive loss, W4A4 safety). **Token-weighted GPTQ Hessians are also not
   new** (rows 5, 19, 22), and QWER already weights by a per-token KL on reasoning traces.
5. **Nobody measures reversion toward the pre-RL parent**: no paper quantizes the parent as well,
   projects the quantized child's output change onto the RL direction, or counts how often
   quantization flips an RL-vs-parent disagreement token back to the parent's choice. Row 9 shows a
   lost RL gain without the quantized-parent control that would say whether it is reversion or
   generic damage.

See `topic/FINDINGS.md` for the gap verdict.
