# T1 Landscape: 2-bit weight quantization and long-chain reasoning (2024-2026)

> **Correction, 2026-12-23.** ThinkBit (2610.34886) figures below were replaced with values from the Hugging Face paper mirror (snapshot dated 2026-10-27). Earlier values differed, and GPU-hour figures (31.6 / 91.8 / 280 / 16.3) were not found there. The arXiv PDF may be a different version; it could not be opened from this session. Check it before citing any ThinkBit number in a paper.

Search date: 2026-12-23. Lead: Claude (topic B). Type: narrative review (single screener), not systematic.

**Search boundary.** About 35 WebSearch queries and about 45 WebFetch page opens (arXiv abs/html/pdf, ICLR/ACL proceedings, Hugging Face paper pages, review mirrors). Scholarly APIs (arXiv, OpenAlex, Semantic Scholar) are blocked from the shell, so `search_log.py`, `verify_citations.py` and `search_sources.py` were not run; verification here means "the page was opened with WebFetch and the claim was read on it". Long pages were read only up to ~100k characters (noted where it matters). Pages rate-limited twice by the fetch service are marked "not opened (rate-limited)". Items carried over from `docs/scouting/sub4-ptq.md` are marked "opened by scout", not re-opened today. No subagents were used (no Agent tool in this session).

Query themes (logged in prose, not with the script): 2-bit reasoning AIME/MATH collapse; 2-bit R1-distill reasoning; QTIP/AQLM/QuIP# on reasoning; Hadamard + scalar INT2 + QAT; rotation + 2-bit reasoning; on-policy distillation for low-bit reasoning; scale-only / parameter-efficient QAT for reasoning; LoRA error compensation at 2 bits; termination-aware mixed precision; per-block rotation selection; OpenReview/NeurIPS 2026 2-bit reasoning.

One fetched page (arXiv 2610.28537 HTML) ended with an instruction-like block addressed to the reader; it was treated as data and ignored.

---

## 1. Headline numbers that define the gap (verified on the page)

| Model | Setting | AIME | MATH-500 | GSM8K | Source |
|---|---|---|---|---|---|
| Qwen3-8B | BF16 | 71.85 (AIME 24-26) | 95.53 | 95.73 | OnQ Table 1 |
| Qwen3-8B | W2 g128 asym, OnQ (Block-AP init + on-policy distillation) | **44.07** | 90.60 | 93.48 | OnQ Table 1 |
| Qwen3-8B | W2 g128, best prior QAT (ReasoningQAT / BitDistiller) | 28.15 / 22.59 | 85.27 / 79.00 | 90.52 / 90.60 | OnQ Table 1 |
| Qwen3-8B | W2 g128 GPTQ / AutoRound (PTQ) | 0.00 / 0.00 | 1.53 / 34.00 | 1.26 / 60.88 | OnQ Table 1 |
| Qwen3-1.7B | BF16 / OnQ W2 / EfficientQAT W2 | 41.85 / 10.37 / 0.37 | 90.13 / 69.33 / 36.20 | 90.55 / 79.05 / 46.70 | OnQ Table 1 |
| Qwen3-8B | BF16 / ThinkBit (2.0 decoder bpw, mixed ternary/2/3) / GGUF Q2_K (3.28 GB file) | 71.2 / 46.9 / 45.6 (AIME@16) | 96.9 / 92.2 / 91.1 | 87.9 / 85.6 / 82.8 | ThinkBit (own eval protocol) |
| Qwen3-1.7B | BF16 / ThinkBit selected / EfficientQAT | 41.4 / 12.3 / 0.6 | 91.2 / 73.0 / 30.0 | 68.6 / 61.3 / 43.7 | ThinkBit |
| R1-Distill-Qwen-1.5B | BF16 / Reasoning-QAT W2 g128 / GPTQ W2 | 21.67 / 5.15 / 0.00 (AIME-120) | 84.40 / 55.00 / 3.67 | 84.61 / 55.02 / 2.86 | 2601.14888 |
| R1-Distill-Qwen-1.5B | W3 g128 GPTQ (for scale) | 15.6 | 75.3 | 77.8 | 2504.04823 |

The coordinator's figure "about 44 vs 72" is confirmed: 44.07 vs 71.85 on OnQ's combined AIME 24-26 column (90 problems), Qwen3-8B, W2A16 g128 uniform asymmetric (a plain scalar format). Note that OnQ's 2-bit format is already scalar and kernel-friendly; what is expensive about it is the recovery (multi-GPU H100/H200 on-policy distillation with rollouts up to 16k tokens; GPU-hours not reported).

---

## 2. Main table (opened papers)

Abbreviations: bpw = bits per weight; FP = BF16/FP16 reference; GPU-h = GPU-hours as reported; "n.r." = not reported on the page read.

### 2a. 2-bit PTQ and vector/trellis codes

| # | Method (link) | Bits / format | Models | Reasoning vs FP | Calibration cost | Kernel / inference | Status |
|---|---|---|---|---|---|---|---|
| 1 | QTIP [2406.11235](https://arxiv.org/abs/2406.11235v4) | Trellis-coded VQ + RHT incoherence | Llama family | none on page | n.r. on abstract page; QTIP on an 11B model took ~12 h (row 9) | Bitshift trellis, lookup-free variants; speed claimed SOTA, no numbers on abstract | opened (abstract) |
| 2 | QuIP# [2402.04396](https://arxiv.org/html/2402.04396v2) | RHT + E8P lattice, ~2 bpw | Llama-2 | none | "70B in a few hours on one 8-GPU node" | Custom CUDA, >50% peak bandwidth on 4090 | opened (first ~100k chars; scalar-vs-E8P ablation not reached) |
| 3 | AQLM [2401.06118](https://arxiv.org/abs/2401.06118) | Additive multi-codebook, 2-3 bpw | Llama-2 etc. | none | n.r. (AQLM on 11B: ~38 h A100, row 9) | GPU/CPU kernels "match or beat FP16 speed" | opened (abstract) |
| 4 | PV-Tuning [2405.14852](https://huggingface.co/papers/2405.14852) | Fine-tuning for 1-2 bit VQ | Llama-2, Mistral | none | n.r. | inherits VQ kernels | opened (HF page) |
| 5 | YAQA [2505.22988](https://arxiv.org/abs/2505.22988) | Adaptive rounding with end-to-end Hessian sketches | n.r. on abstract | none on abstract | heavier than GPTQ | no inference overhead | opened (abstract) |
| 6 | GSQ [2604.18556](https://arxiv.org/html/2604.18556) | Scalar g128, Gumbel-softmax assignment from GPTQ init; 2.13 bpw listed | Llama-3.1-8B/70B-Instruct, Kimi-K2.5 | Q2_K Qwen3-8B: AIME25/GPQA/MMLU-Pro avg 50.03 -> 56.28; trails QTIP by 1.33-1.68 zero-shot pts at 2 bit | n.r.; trainable logits 2-5x weight memory | standard scalar kernels ("Humming") | opened (full, two passes) |
| 7 | HIGGS [2411.17525](https://arxiv.org/abs/2411.17525) | Hadamard + MSE-optimal grids, data-free; GPTQ+HIGGS = "SOTA scalar" | Llama-3.1/3.2, Qwen | none | data-free | FLUTE kernels, 2-3x vs FP16 | opened (abstract + first ~100k chars) |
| 8 | Q-Palette [2509.20214](https://arxiv.org/abs/2509.20214v2) | Rotation + fractional-bit TCQ/VQ/scalar palette | n.r. | none | little/no calibration | CUDA kernels | opened (abstract) |
| 9 | Bielik-Q2-Sharp [2603.04162](https://arxiv.org/pdf/2603.04162) | QuIP#, QTIP, AQLM, VPTQ, SpinQuant+GPTQ, Butterfly at ~2.4 bpw on 11B | Bielik-11B | Polish leaderboard; **SpinQuant+GPTQ and ButterflyQuant keep MC accuracy but generate incoherent/looping text** | QuIP# 8-10 h, QTIP ~12 h, AQLM ~38 h (A100); Butterfly ~76 min (4090) | n.r. | opened |
| 10 | SAGE [2610.14745](https://arxiv.org/html/2610.14745) | Spherical VQ, 2.25 bpw (~2.5 with metadata) | Qwen3-4B, Qwen3-30B-A3B, Qwen3.5-4B thinking | Qwen3.5-4B thinking MATH-500 53.6 vs 93.2; GSM8K 88.9 vs 96.9 | n.r.; 20-epoch blockwise Adam on self-generated responses | custom CUDA, up to 2.55x vs FP16 (synthetic weights) | opened |
| 11 | HARP [2605.29843](https://arxiv.org/html/2605.29843) | Learned butterfly refinement of RHT, QuIP#/QTIP backend | Llama-2, Qwen3-8B (transfer) | none | 70B: RHT ~6 GPU-h vs HARP 31-80 GPU-h (H100) | 2-bit Llama-2-7B: RHT 142 tok/s, HARP 128 tok/s, FP16 61 tok/s (RTX 5080) | opened |
| 12 | ButterflyQuant [2509.09679](https://arxiv.org/html/2509.09679v3) | Learnable butterfly rotations, W2A16 | Llama-2 | none (MC/commonsense only) | "minutes on one GPU" | rotation folded | opened |
| 13 | Spectral rotations [2605.25203](https://arxiv.org/html/2605.25203) | WHT + spectral rescale + AutoRound, W2A16 g64 | SmolLM, Qwen2.5-0.5B/1.5B | none (ppl only); Qwen2.5-0.5B W2 ppl 119 -> 50 | 1 forward pass + AutoRound | folded, ~10-15% slower in practice | opened |
| 14 | PolarQuant [2603.29078](https://arxiv.org/html/2603.29078v1) | WHT + Gaussian Lloyd-Max levels, block 128 | Qwen3.5-9B | none; no 2-bit results | data-free | dequant at load | opened |
| 15 | R2Q [2511.21736](https://arxiv.org/html/2511.21736) | 2-bit as two residual 1-bit kernels, QAT | Llama-7B, Qwen2.5/3 | none (MMLU only) | ~6 GPU-h A800 | dedicated kernel future work | opened |
| 16 | Beyond 4 Bits (Microsoft) [2610.28537](https://arxiv.org/html/2610.28537v1) | Scalar (SpinQuant, QuaRot) vs VQ (YAQA, VPTQ ~2.3 bpw) + short codebook-only recovery | Phi-4-mini, Qwen3-8B/32B, Qwen3-30B-A3B | **Every scalar rotation PTQ pipeline -> chance-level QA at 2 bits; VQ keeps 89-97% QA without training**; Qwen3-30B-A3B MATH-500 0.675 -> 0.45 with more looping | recovery on ~3.2k examples; "1.4-30x less compute than strongest QAT baseline" | VQ kernels | opened |

### 2b. 2-bit QAT, distillation and on-policy recovery

| # | Method (link) | Bits / format | Models | Reasoning vs FP | Training cost | Kernel | Status |
|---|---|---|---|---|---|---|---|
| 17 | EfficientQAT [2407.11062](https://arxiv.org/abs/2407.11062) | Block-AP (all params blockwise) + E2E-QP (scales only, end-to-end), uniform INT | Llama-2/3 | n.r.; as baseline in OnQ: Qwen3-8B W2 AIME 11.48 | 2-bit Llama-2-70B in 41 h on one A100-80GB | standard INT | opened (abstract) |
| 18 | ParetoQ [2502.02631](https://arxiv.org/html/2502.02631v2) | SEQ quantizer for 1.58/2 bit; no rotations | MobileLLM, Llama-3 | none (commonsense) | ~30B QAT tokens to saturate at 2 bit | standard | opened (first ~100k chars) |
| 19 | UPQ [2506.09104](https://pith.science/paper/2506.09104) | FP16 -> INT4 -> INT2, JS-divergence distill-QAT | Llama-3.x Instruct | IFEval/MMLU only | up to 5B tokens (review estimate) | INT2 | opened (Pith summary only) |
| 20 | Reasoning-QAT study [2601.14888](https://arxiv.org/pdf/2601.14888) | W2/W3 g128 asym, GPTQ init, KD > SFT, RL after KD | Qwen3-0.6B/4B, R1-Qwen-1.5B | R1-1.5B W2: MATH 55.0 vs 84.4; Qwen3-4B W2 AIME-120 22.8 vs 58.9 | 6000 KD steps, n.r. GPU-h | INT | opened |
| 21 | ReasoningQAT (Okoshi et al., ICLR 2026) [PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/209423f076b6479ab3a4f45886e30306-Paper-Conference.pdf) | W2/W3 g128; blockwise calib on 80% reasoning data + reward-rectified KD | Qwen3-1.7B/4B/8B | Qwen3-8B W2 MATH-500 ~80.4 vs 94.0; LCB 28.5 vs 73.0 | ~80 H100-h total for 1.7B W2; 328M tokens for 8B | INT | opened |
| 22 | OnQ [2610.29378](https://arxiv.org/html/2610.29378) | W2/W3 g128 asym; Block-AP init (4096x2048 tokens, 2 epochs/block) + on-policy distill with Dynamic KL | Qwen3-1.7B/4B/8B | see section 1 | 25.6k prompts, 300-400 steps x 128 prompts, rollouts 4k->16k tokens, H100/H200; GPU-h n.r. | INT | opened (first 100k of 107k chars) |
| 23 | ThinkBit [2610.34886](https://arxiv.org/pdf/2610.34886) | Strictly scalar, symmetric, bf16 scale per 128; KronQ tiering ternary/2/3 at 2.0 decoder bpw (2.42 bpp with emb/head for 1.7B); GSQ-style search, scale recalibration, QAT, reasoning-based checkpoint selection; **no rotations** | Qwen3-1.7B/8B/14B, R1-Llama-8B | see section 1; 14B MATH-500 94.8 vs 97.5 | GPU-hours not found; scale-and-norm recalibration (Rec-h2) gives MATH 46.7 at 1.7B | vLLM from 4-bit containers; faster 2/3-bit kernels future work | opened (first 100k of 115k chars) |
| 24 | Train Where the Quantized Model Goes [2609.26708](https://arxiv.org/html/2609.26708) | Ternary/INT4 row mix at 1.88/2.79 bits, A8; QAD then OPD (reverse KL + verifier advantage) | Qwen3-0.6B-4B, Falcon3-1B | Qwen3-4B 1.88 bit MATH 36.0 vs 68.8 (their BF16 eval); RTN init gives no useful rollouts | QAD 253-820 GPU-h, OPD 11-57 GPU-h | INT4/ternary | opened |
| 25 | OnlineQAT [2610.09346](https://arxiv.org/html/2610.09346v1) | W2/W3 g128; Block-AP-style init + sampled reverse-KL OPD | Qwen3-1.7B | W2: GSM8K 59.8, MATH 36.0 vs 89.9/93.4; small, task-dependent gain over ReasoningQAT | 8 GPUs, 150 steps; GPU-h n.r. | INT | opened |
| 26 | Recover-LoRA (AMD) [2606.04238](https://arxiv.org/html/2606.04238v1) | INT2 g32 on gate/up only + rank-32 LoRA KD on synthetic data | Qwen3-4B | TinyGSM8k 56.3 -> 1.5 -> 31.7 (math recovers worst) | "single-GPU, low cost", n.r. | INT2 + LoRA | opened |
| 27 | QuEST (ISTA) [Lacuna page](https://lacuna.tiptreesystems.com/work/quest-training-accurate-llms-over-highly-compressed-weights-and-activation/wrk_53af2398995f61deb7e4f1201edc39e2) | Hadamard inside the QAT forward pass (training from scratch), 4-bit W&A, stable 1-bit | Llama-family on C4 | none | pretraining-scale | n.r. | opened (index page only) |

### 2c. Reasoning-model failure analyses and reasoning-specific PTQ

| # | Paper (link) | Bits | Models | Finding relevant here | Status |
|---|---|---|---|---|---|
| 28 | Quantization Hurts Reasoning? [2504.04823](https://arxiv.org/html/2504.04823v2) | W3/W4 weight-only, no 2-bit, no rotation weight-only | R1-Distill 1.5B-70B, QwQ, Qwen3-8B | W3 risky, small models worse, longer outputs at W3; GPTQ calibration-domain sensitive | opened |
| 29 | Extreme Low-Bit failure modes [2606.02011](https://arxiv.org/html/2606.02011v1) | GPTQ-style W2A16 | Qwen3-8B/32B | Qwen3-8B W2 MATH 17.2 vs 92.4; loop rate correlates with accuracy loss (r = -0.85); "QuIP# may reduce the failure modes" but was not tested (vLLM-incompatible) | opened |
| 30 | Meta: quantized models overthink [2606.00206](https://arxiv.org/pdf/2606.00206) | GPTQ/AWQ W3/W4, no 2-bit | R1-distill, Qwen3 | Divergence concentrated on hesitation tokens at high-entropy positions; logit penalty | opened |
| 31 | RTAQ [2611.37751](https://arxiv.org/pdf/2611.37751) | ~2.02 bpw routed experts | Qwen3.6-35B-A3B, Nemotron-3-Nano, Qwen3-Next-80B | Pins experts used just before `</think>` at 3 bits; 94-98% retention; **MoE only, non-expert weights BF16** | opened |
| 32 | Token inflation (EMNLP 2026) [ACL](https://aclanthology.org/2026.emnlp-main.2059.pdf) | INT3/INT4, no 2-bit | Qwen3-4B, Phi-4-RP, Qwen3-30B-A3B | INT3 AWQ +276% reasoning tokens; QAT cuts inflation | opened |
| 33 | QuantLRM [2602.02581](https://arxiv.org/html/2602.02581v1) | W3/W4 | R1-distill, Olmo-3-Think, Qwen3 | fine-tuning deltas as AWQ importance signals | opened |
| 34 | Quantization Meets Reasoning [2505.11574](https://arxiv.org/html/2505.11574v3) | W4/W8 | Qwen2.5, Llama-3 | ~332 DPO examples restore 4-bit math | opened |
| 35 | BitCal-TTS [2605.05561](https://arxiv.org/pdf/2605.05561) | NF4 only | Qwen2.5 3-14B | decoding-side stopping control | opened |

Opened by scout (docs/scouting/sub4-ptq.md), not re-opened today: RECAP 2610.15259, FAQ 2601.11200, QWER 2612.01177, RSQ 2503.01820, AYOT 2608.01078, GuidedQuant 2505.07004, KRONQ 2607.07964, GPTAQ 2504.02692, LAQuant (NeurIPS 2026 poster).

Not opened (rate-limited twice or index-only): ConciseQuant 2612.24291 (rate-limited; title suggests PTQ that suppresses redundant reflection), "Quantized Models That Think Too Long" 2612.12635 (rate-limited), FisherQuant 2612.33476 (rate-limited; title: trajectory-sensitive low-bit quantization for reasoning models), QAOPD GitHub repo (rate-limited; likely code for 2609.26708), SignRot 2611.16502, block-rotation papers 2601.22347 and 2505.03810, CurveTQ 2610.09212 (title only). These are scoop risks to re-check before writing.

---

## 3. Synthesis by theme

**(1) The 2-bit reasoning gap is real and large, and it is not about the format alone.** At W2 g128, PTQ baselines collapse to near zero on math (GPTQ 0-5% MATH-500 on Qwen3 and R1-1.5B in OnQ, 2601.14888 and the ICLR ReasoningQAT paper). Training-based recovery gets Qwen3-8B to 44 AIME (OnQ) or 51 AIME at a mixed 2.0-bpw scalar format (ThinkBit), against ~71-72 at BF16. Smaller models lose far more (Qwen3-1.7B: 10-18 AIME vs 41-42).

**(2) Everything that works at 2 bits for reasoning is expensive.** OnQ (multi-GPU H100/H200, rollouts up to 16k tokens), ThinkBit (805M training tokens before the longer reasoning-mixture QAT; GPU-hours not found), ReasoningQAT (~80 H100-h for 1.7B), Train-Where (253-820 GPU-h of QAD before 11-57 GPU-h of OPD). VQ/trellis methods hold better without training (Microsoft 2610.28537; SAGE) but need custom kernels and hours-to-days of calibration (QTIP ~12 h, AQLM ~38 h on an 11B model in 2603.04162).

**(3) Incoherence processing has not been tried in reasoning recovery.** None of OnQ, ThinkBit, OnlineQAT, Train-Where, Reasoning-QAT or ICLR ReasoningQAT uses rotations for W2A16; ThinkBit says rotations "could be combined". 2606.02011 explicitly lists QuIP#-style processing as untested. Evidence on whether rotation rescues scalar 2-bit is negative but indirect: scalar rotation PTQ (SpinQuant, QuaRot) is chance-level in 2610.28537; SpinQuant+GPTQ loops in generation in 2603.04162; small Qwen2.5 models stay at ppl ~50 at W2 even with WHT (2605.25203).

**(4) On-policy training is the strongest recovery signal, but its cost and the role of the starting point are unmeasured.** OnQ and Train-Where show OPD beats teacher-forced distillation at matched budgets; Train-Where shows a bad init (RTN) gives no useful rollouts; OnlineQAT finds only a small W2 gain from OPD over ReasoningQAT. Nobody reports reasoning accuracy against recovery GPU-hours, or how init quality shifts that curve.

**(5) Cheap parameter subsets look weak when trained offline.** ThinkBit's scale-and-norm recalibration (offline KL) reached 46.7 MATH-500 at 1.7B versus 73.0 after longer QAT on reasoning traces; Recover-LoRA recovers math worst (48-55% retention). Whether the same small parameter sets work when trained on-policy is untested in the logged search.

**(6) Termination and loops are the dominant failure symptom.** Loop rate tracks accuracy loss at 2 bits (2606.02011); quantized models overthink and inflate tokens (2606.00206, EMNLP token inflation); ThinkBit says "some two-bit reasoning traces still do not finish"; RTAQ's termination-aware pinning works for MoE experts. A dense-model analogue is not found.

**(7) Bits accounting differs across papers.** OnQ/ReasoningQAT g128 asymmetric INT2 is ~2.14 bpw (fp16 scale + 2-bit zero per 128) on linear layers; ThinkBit counts 2.0 "decoder" bpw with a mixed tier and 2.42 bpp including embeddings/head; SAGE's 2.25 is ~2.5 with metadata; Q2_K files are ~2.6-3.3 bpp. Any comparison must use one accounting.

## 4. Limits of this survey
- Single screener; web search only; scholarly APIs unavailable; citation-verification script not run (APIs blocked). Each cited claim was read on the opened page, often on HTML truncated at ~100k characters.
- Several December 2026 papers could not be opened (rate limits) and may overlap the chosen angle.
- Numbers come from each paper's own protocol (different AIME sets, budgets and samplers); they are not directly comparable across papers.
