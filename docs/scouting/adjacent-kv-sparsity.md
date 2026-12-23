# Scout report: adjacent LLM efficiency methods (KV cache, sparsity, low-rank compensation, distillation) and how they interact with reasoning models

Search date: 2026-12-23. Scout sub-area: KV-cache compression, weight and activation sparsity, low-rank compression and error compensation, distillation for low-bit recovery, with a focus on long chain-of-thought (CoT) reasoning models and long context.

## 0. Method and limits (read first)

- About 40 web searches (WebSearch) plus about 45 page opens (WebFetch) across arXiv abs/html/pdf pages, OpenReview, PMLR, the NeurIPS/ICML/ICLR virtual sites and one Wikipedia page. Shell access to arXiv, OpenAlex and Semantic Scholar APIs is blocked here, so the skill scripts `search_log.py`, `search_sources.py`, `overlap_matrix.py` and `verify_citations.py` were **not run**. The novelty verdicts below therefore come from a manual, logged-in-prose search, not from the scripted gate.
- Citation rule: every paper with a link below was opened with WebFetch, at least at abstract level, and the summary comes from that page. Items marked **(not opened)** are named from memory or from search titles only and must be checked before they go into a paper.
- Several fetched pages were cached copies and some long pages were cut off before their Limitations sections; where that happened it is said.
- Biggest finding of the search: **compression x reasoning is now one of the most crowded corners of efficient ML.** In late 2026 alone there are papers on reasoning-aware PTQ calibration (RECAP), on-policy distillation for low-bit reasoning (OnQ), reasoning-aware pruning calibration (RAC, SSGR, OBC-Prune), token-inflation diagnosis (two papers), decoding fixes for quantized overthinking (logit penalty, RATIO, RAPS, ReSET), a failure taxonomy (collapse/dilation/non-termination), reasoning KV eviction (R-KV, ThinKV, Crystal-KV, RaaS, value-aware stochastic eviction), 2-bit reasoning KV quantization (KVarN, MixKVQ), and even recurrent-state rounding in hybrid models (Lost in Rounding, Low-Discrepancy Dither). Any topic must dodge all of these.

## 1. Landscape: the most important 2024-2026 papers (opened)

### Reasoning x compression: diagnosis
| Paper | What it does | Known weakness / gap |
|---|---|---|
| [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/html/2504.04823v2) | Benchmarks weight-only, KV and weight-activation quant on R1-Distill 1.5B-70B, QwQ, Qwen3. W8A8KV8 ~lossless; W4 and KV4 near-lossless on large models; W3 risky; low bits lengthen outputs in small models. | Empirical only; no method. |
| [Quantization Inflates Reasoning (2606.25519)](https://arxiv.org/pdf/2606.25519) | Defines CoT Token Inflation Ratio; INT3 can inflate CoT by 276-292% on Qwen3-4B; reasoning-domain calibration helps; only QAT (DiscQuant) was Pareto-dominant. | Weight-only; 3 models; no mechanism. |
| [Quantized Reasoning Models Think They Need to Think Longer (2606.00206, NeurIPS 2026 oral)](https://arxiv.org/html/2606.00206v1) | Quantization KL concentrates on hesitation/branching tokens ("Wait", "Alternatively"); per-position KL tracks FP entropy (Spearman 0.92); fixed logit penalty on 50 markers cuts CoT 12-23%. | Hand-curated markers, fixed lambda; a decoding patch, not a cause. |
| [How Compression Breaks Long CoT (2612.11997)](https://arxiv.org/pdf/2612.11997) | Pre-registered taxonomy: collapse, dilation, non-termination over RTN/GPTQ/AWQ/GGUF/Wanda/SparseGPT; compressed models start loops from states the dense model leaves. | States explicitly: internal cause unidentified; calibration on reasoning traces not studied; remedies "should target the reasoning itself". |
| [Hold Onto That Thought (2512.12008)](https://arxiv.org/html/2512.12008v1) | Benchmarks StreamingLLM, H2O, SnapKV-D, R-KV, KNorm on R1-Distill 7-14B; heavy-hitter methods win for reasoning; eviction can **lengthen** traces; KNorm causes non-terminating loops. | 2048-token cap, 100 questions. |
| [Extreme Low-Bit Inference in Reasoning Models (2606.02011)](https://arxiv.org/html/2606.02011) | W2 Qwen3-8B/32B: path-finding vs commitment failures; FP16 planning plus loop rescue lifts Qwen3-8B MATH-500 from 17.2% to 74.2%. | Needs an FP16 fallback model; GPTQ only. |

### Reasoning x compression: methods
| Paper | What it does | Known weakness / gap |
|---|---|---|
| [RECAP (2610.15259)](https://arxiv.org/pdf/2610.15259) | PTQ calibration on self-generated FP trajectories with long regenerated prefixes plus a key/value read-geometry loss; W4A4KV4 on R1-1.5B/7B, Qwen3-4B; +6.3 points over FlatQuant. | Mechanism not isolated; statistics from the FP model are not updated. |
| [Right On Q / OnQ (2610.29378)](https://arxiv.org/pdf/2610.29378) | Block-wise init plus on-policy distillation with dynamic KL; W2/W3 Qwen3 1.7-8B; +10 points over BitDistiller at 2-bit 8B. | Training-heavy; still far below FP on AIME (44 vs 72). |
| [Reasoning-QAT systematic study (2601.14888)](https://arxiv.org/html/2601.14888v1) | KD beats SFT for QAT; GPTQ init; RL only after a KD cold start. | Empirical workflow. |
| [QAT for Ultra-Low-Bit Reasoning (ICLR 2026 submission)](https://openreview.net/pdf/ee0ea14cd2283b1fee1902a6811796b443849c5c.pdf) | 80/20 reasoning/pretrain calibration mix plus teacher-guided reward rectification; Qwen3 1.7-8B at 2-3 bit. | Quantized models still generate more tokens (flagged as open). |
| [QuantLRM (2602.02581)](https://arxiv.org/pdf/2602.02581v1) | Uses fine-tuning weight updates (SFT/DPO/RL deltas) as channel-importance signals in an AWQ-style search; biggest gain (+6.55) on the RL model Olmo-3-7B-Think. | Does **not** measure delta erasure or reversion to the pre-RL parent (checked on the html page); no gain at 4-bit. |
| [RAC: Pruning via CoT reconstruction (2509.12464; NeurIPS 2025 / ICLR 2026)](https://arxiv.org/html/2509.12464v1) | Adds on-policy CoT activations to SparseGPT calibration; big MATH-500 gains on R1-Distill-Qwen. | Cost of generating traces. |
| [Think Before You Prune / SSGR (2511.18864)](https://arxiv.org/html/2511.18864v1) | Selective self-generated calibration for pruning reasoning models; +10-13% over C4 calibration. | Up to 14B only. |
| [OBC-Prune (2609.17890)](https://arxiv.org/pdf/2609.17890) | Token-weighted calibration from correct vs incorrect rollouts and sentence-level causal scores; Wanda/SparseGPT/ALPS. | Small margin over SSGR at some settings. |
| [RATIO (2609.39801)](https://arxiv.org/pdf/2609.39801) | Finds quantization-sensitive overthinking tokens, applies per-token logit penalties. | Static penalties; mostly W3. |
| [RAPS (2612.12491)](https://arxiv.org/pdf/2612.12491) | Risk-adaptive answer probing to stop quantized models early; -50.8% tokens. | Verifiable tasks only. |
| [ReSET (2606.13233)](https://arxiv.org/pdf/2606.13233) | Entropy- and step-aware temperature for NVFP4 W4A4 reasoning. | Decoding-only patch. |

### KV cache
| Paper | What it does | Known weakness / gap |
|---|---|---|
| [R-KV (2505.24133)](https://arxiv.org/html/2505.24133v4) | Decode-time eviction scoring attention importance plus key redundancy; lossless at 10% budget on AIME (R1-Llama-8B). | Not paged-attention compatible. |
| [RaaS (2502.11147)](https://arxiv.org/pdf/2502.11147) | Milestone-token timestamps for reasoning eviction; O(L) memory. | Weak at small budgets. |
| [ThinKV (2510.01290)](https://arxiv.org/html/2510.01290v1) | Thought-type-aware hybrid of KV quant and eviction; <5% of KV near-lossless. | Thought labels need calibration. |
| [Crystal-KV (2601.16986)](https://www.arxiv.org/pdf/2601.16986) | Answer-first LRFU eviction for CoT; 90.9% HBM savings. | Code placeholder; two domains. |
| [KVarN (2606.03458)](https://arxiv.org/pdf/2606.03458) | Calibration-free 2-bit KV via Hadamard plus Sinkhorn-style variance normalization; error accumulation in reasoning blamed on per-token magnitude errors. | No serving-stack support for 2-bit KV. |
| [MixKVQ (2512.19206)](https://arxiv.org/pdf/2512.19206) | Query-aware mixed-precision key channels; ~2.3 bits near-BF16 on R1-Distill-32B. | - |
| [Palu (2407.21118)](https://arxiv.org/html/2407.21118v2) | Low-rank KV via SVD of K/V projections plus quant. | LongBench drops at 50% rank cut. |
| [TurboQuant (Wikipedia summary of the 2025 Google paper)](https://en.wikipedia.org/wiki/TurboQuant) | Random rotation plus scalar quant, with a 1-bit QJL residual giving **unbiased** inner products; ~3.5 bits quality-neutral. | - |

### Sparsity and low-rank compensation
| Paper | What it does | Known weakness / gap |
|---|---|---|
| [EoRA (2410.21271; NVIDIA, ICLR 2026 workshop per NVIDIA page)](https://arxiv.org/html/2410.21271v4) | Training-free low-rank residual paths in the activation eigenspace for 2:4-pruned and 3/4-bit models. | Extra latency without a custom kernel; generic calibration. |
| [Align, Then Correct (2610.08164)](https://arxiv.org/pdf/2610.08164) | Asymmetric Fisher-weighted low-rank compensation plus a natural-gradient step; beats EoRA/QERA/LQ-LoRA at 2-bit Qwen3. | Hyperparameters tuned on the WikiText-2 test split; no reasoning eval. |
| [ProjQ (2606.00494, ICML 2026)](https://arxiv.org/pdf/2606.00494) | Alternates projection and GPTQ so the leftover error is the part an adapter can fix. | Small GSM8K gains. |
| [LoPRo (2601.19675)](https://arxiv.org/pdf/2601.19675) | Low-rank first, then permuted block rotation on the residual; full Hadamard hurts low-rank. | - |
| [SLiM (2410.09615, ICML 2025)](https://arxiv.org/html/2410.09615v4) | One-shot 4-bit plus 2:4 plus saliency low-rank adapters. | Still trails dense. |
| [TEAL (2408.14690, ICLR 2025)](https://arxiv.org/html/2408.14690v3) | Training-free magnitude activation sparsity; 40-50% with 1.53-1.8x decode speedups. | Never evaluated on long CoT. |
| [RoShift (2611.20549)](https://arxiv.org/pdf/2611.20549) | Lazy shift plus weight-aware rotation for activation sparsity; beats TEAL. | Base models only; decode tests capped at 256 tokens. |

### Hybrid / recurrent models (also crowded)
- [Lost in Rounding (2611.12127)](https://arxiv.org/pdf/2611.12127): bf16 RTN recurrent state makes hybrid reasoning models think longer; stochastic rounding fixes most of it.
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (2609.39185)](https://arxiv.org/pdf/2609.39185): a Weyl dither beats stochastic rounding on Mamba/hybrid state caches (recurrent states only).

### Background facts used by the top pick
- [RL Finetunes Small Subnetworks (2505.11711)](https://arxiv.org/html/2505.11711): 68.5-96.0% of parameters unchanged after RL; the updates are sparse but nearly full rank.
- [Beyond the 80/20 Rule (2506.01939)](https://arxiv.org/abs/2506.01939): RLVR mainly adjusts the entropy of high-entropy "fork" tokens (~20% of tokens).
- [Catastrophic Failure of LLM Unlearning via Quantization (2410.16454)](https://arxiv.org/html/2410.16454v2): 4-bit quantization brings back ~83% of "forgotten" knowledge, because small unlearning updates fall inside one quantization step.
- [DAQ: Delta-Aware Quantization (2603.22324)](https://arxiv.org/html/2603.22324v1): data-free scale search that maximizes sign or cosine preservation of the post-training delta; **FP8 only, toy SFT on DeepSeek-V3**; lists INT4/INT3 and math as future work.
- [Alignment-Aware Quantization (2511.07842)](https://arxiv.org/html/2511.07842v3): a contrastive PTQ loss that pulls toward the aligned model and pushes away from the pre-aligned model on top-diff tokens; W4A4 safety only.
- [Impact of Quantization on LRM RL (2511.15694, NeurIPS 2025 workshop)](https://arxiv.org/pdf/2511.15694): PTQ after RL stays close to FP; quantizing during RL hurts.
- [L1 / LCPO (2503.04697)](https://arxiv.org/abs/2503.04697): RL for length control, producing "short reasoning models". The checkpoint names and the DeepScaleR parent were **not confirmed** on the opened page.

## 2. Candidate topics

Scores come from the research-ideation skill's `evaluate_matrix.py` (criteria: novelty margin x3, scoop risk x2 (lower is better), cheap falsifiability x2, compute fit x1.5, SOTA potential x2). The ratings fed into it are my own judgement, so treat the numbers as a transparent ranking, not a measurement. Weight sensitivity at +/-10% did not change the order.

| Rank | Candidate | Score |
|---|---|---|
| 1 | C1 Parent-anchored quantization of RL-tuned reasoning models | 78.6 |
| 2 | C2 Fork-gated activation sparsity / precision for long CoT | 57.1 |
| 3 | C4 Dithered value-cache rounding for 2-bit KV in long CoT | 50.0 |
| 4 | C3 Loop-onset contrastive low-rank compensation | 46.4 |

---

### C1. "Quantization undoes RL": parent-anchored quantization for RL-tuned reasoning models (TOP PICK)

**(a) Gap and evidence.**
- RL updates are tiny and sparse ([2505.11711](https://arxiv.org/html/2505.11711): 68.5-96% of weights unchanged), and an INT4/INT3 group step is orders of magnitude coarser than bf16 resolution. The same mechanism makes 4-bit quantization **undo unlearning** ([2410.16454](https://arxiv.org/html/2410.16454v2)).
- RLVR acts mostly on high-entropy fork tokens ([2506.01939](https://arxiv.org/abs/2506.01939)), and quantization damage also concentrates on high-entropy fork/hesitation tokens ([2606.00206](https://arxiv.org/html/2606.00206v1)). Nobody has connected the two.
- QuantLRM's biggest win was on the RL model (+6.55 vs +1.65 for SFT models), which hints that RL-acquired behavior is fragile, but it never measured delta erasure or reversion (checked). DAQ explicitly leaves INT4/INT3 and math to future work.
- Hypothesis H1 (falsifiable): low-bit PTQ of an RL-tuned reasoning model erases a disproportionate fraction of the RL delta, so the quantized model's next-token distributions **regress toward its pre-RL parent**, concentrated at fork tokens. This reversion explains a measurable share of token inflation and overthinking, especially for RL-for-conciseness models.
- Predictions: (P1) delta retention cos(Q(W_RL) - W_parent, ΔW) falls well below 1 at INT4/INT3 g128, and below that of a random matched-norm delta (control). (P2) A reversion index R = KL(q || RL) / [KL(q || RL) + KL(q || parent)] on RL-model trajectories is < 0.5, i.e. q sits closer to the parent than chance, and is lowest at high-entropy positions. (P3) For a length-RL model (L1-style), the quantized model's CoT length moves toward the parent's length.

**(b) Closest work and what it does not do.**
- [QuantLRM](https://arxiv.org/pdf/2602.02581v1): uses deltas only as AWQ channel-importance scores; no reversion analysis, no fork-token link; no 4-bit gain.
- [DAQ](https://arxiv.org/html/2603.22324v1): delta-aware scale search; FP8 only, data-free, toy SFT style task, no reasoning, no rounding control.
- [AAQ](https://arxiv.org/html/2511.07842v3): parent-contrastive PTQ loss, but for safety at W4A4 with OSTQuant; no reasoning, no length, no weight-only low-bit.
- [RECAP](https://arxiv.org/pdf/2610.15259), [RAC](https://arxiv.org/html/2509.12464v1), [OBC-Prune](https://arxiv.org/pdf/2609.17890): reasoning-trace calibration, but never use the pre-RL parent as a reference.
- [Quantized Delta Weight Is Safety Keeper (2411.19530)](https://arxiv.org/html/2411.19530v1): compresses only the delta (1-bit sign), for safety; a different setting.

**(c) Proposed method: Parent-Anchored Quantization (PAQ).**
1. *Parent-discriminative calibration weights.* Generate ~128 traces from the RL model. For every token position t compute w_t = KL(π_RL || π_parent) (one teacher-forced pass of each FP model), floored and normalized. Use the weighted Hessian H = Σ_t w_t x_t x_tᵀ in GPTQ and in any low-rank compensator, so the solver spends its error budget preserving exactly the positions where RL changed behavior (mostly fork tokens).
2. *Delta-aligned rounding.* Inside GPTQ's column loop, add a penalty on the part of the output error that cancels the delta: minimize ||X E||²_H + λ · ReLU(−⟨X E_col, X ΔW_col⟩), or, simpler and closed form, pick each group's scale/zero-point by a DAQ-style search on the **activation-weighted** delta cosine instead of the raw weight cosine.
3. *Optional rank-r compensator* (EoRA-style, r = 16-64) fitted to the residual under the same weighted Hessian, to report results with and without extra parameters.

What changes versus GPTQ: the calibration Hessian (step 1) and the rounding/scale criterion (step 2). Both are cheap.

**(d) Why it could beat baselines; metrics.** If H1 holds, standard PTQ wastes capacity on behavior the parent already has and loses the small RL-specific signal; PAQ targets that signal directly. Baselines: RTN, GPTQ (C4), GPTQ with self-generated reasoning calibration (RAC-style), AWQ, QuantLRM, DAQ ported to INT, AAQ-style contrastive loss ported to weight-only, EoRA (same rank). Metrics: MATH-500, AIME24/25 (avg@8), GSM8K accuracy; mean CoT length and CTIR; non-termination rate; delta retention; reversion index R. Report mean +/- CI over 3 seeds.

**(e) Compute.** All on 1.5B pairs, so a free T4/P100 works with simulated (dequantized fp16) weights. Use a 24 GB GPU with vLLM for 8k-16k-token generation. Candidate pairs (checkpoint names **not opened**, verify on Hugging Face first): DeepSeek-R1-Distill-Qwen-1.5B -> DeepScaleR-1.5B-Preview -> L1-Qwen-1.5B (length RL); R1-Distill-Qwen-1.5B -> Nemotron-Research-Reasoning-Qwen-1.5B (ProRL); Olmo-3-7B-Think-DPO -> Olmo-3-7B-Think (pair confirmed in QuantLRM's paper) on the rented GPU. GPTQ on 1.5B takes minutes; one MATH-500 sweep (500 x 8k tokens) is ~1-2 h per config on a 4090 with vLLM.

**(f) Scoop risk: MEDIUM.** DAQ's authors announced INT4/INT3 and math as next steps; QuantLRM's group already holds the delta-as-signal idea; AAQ's contrastive loss could be ported to reasoning quickly. Active groups seen in this search: Haotong Qin and co-authors (RECAP), Hanyang University / Jungwook Choi (Align-then-Correct), Huawei CSL (KVarN), Intel (Precision on Demand), Penn State (unlearning-quantization and RL-quantization papers), plus the usual MIT Han lab and IST Austria (not opened in this search). Move fast on the diagnostic.

**(g) Venue.** A crisp finding ("quantization undoes RL, like it undoes unlearning") plus a simple fix that beats QuantLRM/RAC on accuracy *and* length is NeurIPS/ICLR-main material if it holds across 3+ model pairs. Otherwise TMLR, or the ENLSP / efficient-reasoning workshops. The diagnostic alone is a strong workshop paper.

---

### C2. Fork-gated activation sparsity (and precision) for long CoT

**(a) Gap.** TEAL was never run on long CoT, and RoShift capped decoding at 256 tokens on base models ([TEAL](https://arxiv.org/html/2408.14690v3), [RoShift](https://arxiv.org/pdf/2611.20549)). Damage from compression concentrates at high-entropy fork steps ([2606.00206](https://arxiv.org/html/2606.00206v1)). Hypothesis: uniform activation sparsity hurts long CoT mainly through a small set of fork steps, so a gate that runs **dense** on predicted-fork steps (from the previous step's entropy and top-2 margin) keeps the same average sparsity with much less accuracy loss and length inflation.

**(b) Closest.** [Precision on Demand (2611.14418)](https://arxiv.org/pdf/2611.14418): entropy/margin-gated 4-to-8-bit escalation; Qwen3-0.6B, non-thinking mode, simulated, 384-token cap; the authors list a thinking-mode run as next work. [FlexQuant](https://arxiv.org/html/2506.12024v3): PPLE sliding-window INT8/INT4 switching, no reasoning. [DP-LLM](https://arxiv.org/html/2508.06041v1): per-layer error-estimator precision. [MoBiQuant](https://arxiv.org/pdf/2602.20191): learned token router, only GSM8K. [R-Stitch](https://arxiv.org/pdf/2507.17307): entropy switching between two different models. None gates **activation sparsity** on reasoning traces.

**(c) Method.** TEAL thresholds at two levels (e.g. 60% and 0%). Gate g_t = 1[H(p_{t-1}) > τ or margin_{t-1} < m]. On gated steps, run dense, or optionally re-run the step dense if the sparse pass's own entropy is high (the "escalate" variant). Calibrate τ for a target average sparsity. Also try a precision knob (3-bit base plus residual bit-plane) for a 2-D gate.

**(d) Baselines/metrics.** Uniform TEAL and RoShift at matched average sparsity; random gating at the same dense fraction (key control); Precision on Demand-style gating. MATH-500, AIME, GSM8K accuracy, CoT length, measured batch-1 tokens/s.

**(e) Compute.** TEAL kernels exist; R1-Distill-Qwen-1.5B/7B on a single 24 GB GPU; first test is training-free.

**(f) Scoop risk: MEDIUM-HIGH.** The gating idea is public (Intel paper) and transfers trivially to sparsity.

**(g) Venue.** ES-FoMo / ENLSP workshop or MLSys short with real kernels.

---

### C3. Loop-onset contrastive low-rank compensation for compressed reasoning models

**(a) Gap.** [How Compression Breaks Long CoT](https://arxiv.org/pdf/2612.11997) shows compressed models enter loops from states the dense model leaves, and says remedies should target reasoning itself (untested).
**(b) Closest.** [RePAIR (ICML 2026)](https://proceedings.mlr.press/v306/lee26bb.html) already trains on loop-onset continuation pairs, but for pruned non-reasoning LLMs. [Reasoning Again with a Quarter of the Experts (2611.20419)](https://arxiv.org/pdf/2611.20419) trains a low-rank correction against loops after expert pruning. [OnQ](https://arxiv.org/pdf/2610.29378) and [OBC-Prune](https://arxiv.org/pdf/2609.17890) already cut non-termination.
**(c) Method.** Collect prefixes where a 2:4-pruned or W3 model loops and the dense model continues; fit a closed-form or few-step rank-32 compensator whose objective matches dense next-token distributions on those prefixes only (contrastive margin against the loop token).
**(d) Baselines.** EoRA, RAC/SSGR calibration, OBC-Prune, loop-rescue decoding. Metrics: non-termination rate, accuracy, length.
**(e) Compute.** 1.5B-7B, one GPU, hours.
**(f) Scoop risk: MEDIUM-HIGH** (RePAIR authors are one step away). **(g)** Workshop.

---

### C4. Dithered value-cache rounding for 2-bit KV in long CoT

**(a) Gap.** KVarN blames reasoning error accumulation on biased per-token magnitudes ([2606.03458](https://arxiv.org/pdf/2606.03458)). Stochastic rounding and a Weyl dither fix recurrent-state drift ([2611.12127](https://arxiv.org/pdf/2611.12127), [2609.39185](https://arxiv.org/pdf/2609.39185)), but the dither paper covers recurrent states only. Hypothesis: RTN value-cache errors are correlated across tokens and do not average out under attention, while dithered/unbiased value rounding makes aggregated value error shrink with the number of attended tokens.
**(b) Closest.** [TurboQuant](https://en.wikipedia.org/wiki/TurboQuant) already gives unbiased inner products for keys (QJL residual); [KVarN](https://arxiv.org/pdf/2606.03458), [MixKVQ](https://arxiv.org/pdf/2512.19206); KIVI (not opened).
**(c) Method.** KIVI-2bit with a low-discrepancy dither on value rounding (deterministic, no RNG), keys unchanged.
**(d)** vs KIVI, KVarN, TurboQuant at equal bits; AIME/MATH-500 accuracy, length, loop rate.
**(e)** Very cheap (1.5B, fake-quant KV in HF).
**(f) Scoop risk: MEDIUM-HIGH**, and the effect may be small. **(g)** Workshop.

## 3. Recommendation and first experiment

**Best pick: C1 (parent-anchored quantization / "quantization undoes RL").** It is the only candidate where the 2026 search found the core claim untested: no opened paper measures reversion of RL-tuned reasoning models toward their pre-RL parent under PTQ. It links two well-supported 2025 facts (sparse, tiny RL updates; RL and quantization damage both concentrate on fork tokens) into one falsifiable mechanism, and it gives a clear method lever (the parent as a contrastive reference). **Second pick, as a cheap side bet: C2.**

**First experiment for C1 (one day, falsifies H1 before any method work):**
1. *Weight-level, CPU or T4, < 1 h.* Load R1-Distill-Qwen-1.5B (parent) and DeepScaleR-1.5B (RL child; verify name). For every linear layer compute ΔW, the fraction of |ΔW| < half the RTN step for INT4 and INT3 g128, and delta retention cos(Q(W_RL) − W_parent, ΔW) for RTN and GPTQ (128 C4 samples). Control: the same metrics for a random delta with matched per-row norm and sparsity added to the parent.
2. *Function-level, T4 or 24 GB GPU, ~1 h.* Sample 50 MATH-500 traces from the RL model in FP16 (8k cap). Teacher-force them through parent, RL, RL-W4, RL-W3 (fake-quant GPTQ) and compute per-token KL(q || RL), KL(q || parent) and KL(RL || parent). Compute the reversion index overall and in high- vs low-entropy deciles.
3. *Behavior-level, 24 GB GPU with vLLM, ~2-3 h.* Run MATH-500 (all 500, 8k budget, temperature 0.6, 2 seeds) for parent, RL, RL-W4 and RL-W3. Record accuracy, mean length and cap-hit rate. Repeat with an L1-style length-RL child if available, where reversion predicts a visible move back toward the parent's longer traces.
- **Kill criterion:** if retention at INT4 is >= 0.95 and not below the random-delta control, and R is about 0.5 with no entropy dependence, H1 is false; drop C1 and move to C2.
- **Go criterion:** if R << 0.5 at W3/W4 and the fork-token deciles carry most of it, implement PAQ step 1 (weighted Hessian, ~50 lines on top of GPTQ) and compare against GPTQ, RAC-style self-calibration and QuantLRM on MATH-500 and AIME within the next 8-9 h run.

## 4. Ideas killed and why

| Idea | Killed by |
|---|---|
| Reasoning-aware KV eviction (thought/segment-aware, redundancy-aware, answer-first) | R-KV, RaaS, ThinKV, Crystal-KV, Value-Aware Stochastic KV Eviction (search hit 2606.03928, not opened), and the 2512.12008 benchmark. Extremely crowded. |
| 2-bit KV quantization tuned for reasoning | KVarN, MixKVQ, ThinKV's quant part, RECAP's KV4 calibration. |
| Self-generated / on-policy reasoning traces as calibration for PTQ or pruning | RECAP (PTQ), RAC, SSGR, OBC-Prune (pruning), the Quantization Inflates Reasoning calibration study. |
| On-policy distillation or QAT to recover low-bit reasoning | OnQ, Reasoning-QAT study, ICLR 2026 ultra-low-bit QAT submission, DiscQuant result in 2606.25519. |
| Decoding-time fixes for quantized overthinking (logit penalties, early stop, temperature) | 2606.00206 logit penalty, RATIO, RAPS, ReSET, loop rescue in 2606.02011, loop detector in 2612.11997. |
| Entropy-gated precision escalation (weight bits) at uncertain steps | Precision on Demand (2611.14418) does the core; FlexQuant, DP-LLM, MoBiQuant nearby. Only the thinking-mode extension is left, folded into C2. |
| Quantized/rounded recurrent state in hybrid models for long reasoning | Lost in Rounding, Low-Discrepancy Dither, Joint KV and Recurrent-State Quantization (search hit 2611.38968, not opened). |
| Low-rank compensation improvements on generic text (asymmetric targets, joint quantizer-adapter design, rotation ordering) | Align-then-Correct, ProjQ (ICML 2026), LoPRo; a tight race between strong groups. |
| Sparse + low-rank + quant one-shot | SLiM (ICML 2025), EoRA (covers 2:4 plus 4-bit). |
| KV compression for agentic multi-turn work | AgentKV (ICML 2026), StepKV, TRACE (search titles only, not opened); crowded. |
| Memory-vs-accuracy trade-off studies for reasoning (quantize vs smaller model vs KV budget) | "Not All Bits Are Equal" (ICLR 2026 poster, search title only, not opened), 2612.11997 guidance. |

## 5. Not checked / limits

- Scripted multi-database search (OpenAlex, Semantic Scholar, arXiv API), citation verification and the overlap-matrix gate were not run (API access blocked). Novelty verdicts are "no close prior work found in this manual web search", never "no prior work exists".
- Several summaries come from cached pages, and some Limitations sections were cut off (noted inline).
- Hugging Face checkpoint names for the C1 model pairs (DeepScaleR, L1, ProRL) were not opened; verify them before running.
- Not searched: Chinese-language venues, patents, OpenReview submissions not surfaced by web search, very recent (last ~2 weeks) arXiv listings that search engines may not index yet.

## 6. Skills used

- `literature-review`: search boundary, the rule to cite only opened sources, "not opened" marking, and the limits section. Its scripts were not run (no API access).
- `novelty-prior-art-check`: decomposed each idea into problem/method/data/claim, ran 6+ query variants per idea (especially C1: delta-aware quantization, unlearning analog, AAQ, QuantLRM checks), named the closest prior work, and wrote "found in logged search" style verdicts. The `search_sources.py` and `overlap_matrix.py` scripts were not run.
- `research-ideation`: diverged to ~14 ideas, converged with `evaluate_matrix.py` (weighted scores and weight-sensitivity check, run locally), and recorded the strongest objection per idea (scoop risk / closest work).
- `hypothesis-generation`: wrote C1 as an explicit hypothesis with predictions P1-P3, controls (random matched delta, random gating in C2) and kill/go criteria, keeping hypothesis, prediction and evidence separate.
- `llm-compression`: practical facts for the plans (GPTQ/AWQ/Wanda tooling; use `gptqmodel` not the stale `auto-gptq`; evaluate before/after with identical decoding; fake-quant on T4 because Marlin-style kernels need newer GPUs).
