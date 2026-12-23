# Low-precision training and optimizer design: research scouting report

Scout: sub-area "low-precision training and optimizers" (QAT recipes, FP8/FP4 training, low-bit optimizer states, precision scaling laws, Muon/Shampoo/SOAP and quantization, STE alternatives).
Search date: 2026-12-23. Search boundary: about 35 WebSearch queries and about 45 WebFetch page reads (arXiv abs/html/pdf pages, ICLR/ICML/NeurIPS/PMLR pages, two GitHub/blog pages). Shell access to the arXiv, OpenAlex and Semantic Scholar APIs was blocked, so every search ran through one web search engine. Every paper cited below was opened with WebFetch unless it is marked "not opened". Summaries come from the fetched page text. Some long pages were read only in part, and where that matters it is said.

Status words: every topic below is a **candidate**. "Novelty" means "not located within the search boundary above". It does not mean "nobody has done this".

---

## 0. One-paragraph summary

The clearest weakness in this sub-area in late 2026 sits where optimizers meet quantization. **Muon is now the default strong optimizer (modded-nanogpt, nanochat, Kimi, NVIDIA's own runs), but Muon-trained models lose the most accuracy under 4-bit quantization** (Beyond Outliers, ICLR 2026). Meanwhile, Outlier-Safe Pre-Training claims that Muon makes models *easier* to quantize, and theory claims that Muon is *more* tolerant of quantization noise. Nobody has fixed the fragility, and nobody has worked out where in training it forms. A second open problem: **every FP4-training study that explains its loss gap uses AdamW only**. Whether Muon gets hurt more or less by FP4 gradient noise is untested, and there are good reasons on both sides. Both questions can be tested on a single rented RTX 4090 or A100 with GPT-2-small-scale runs. Best pick: **Topic 1 (fix Muon's quantization fragility, starting with a cooldown-localization experiment)**. Runner-up: **Topic 2 (Muon under FP4 GEMMs, with noise-calibrated spectral shrinkage)**.

---

## 1. Landscape: the papers that matter (2024-2026)

All were opened unless marked otherwise.

| # | Paper | What it does | Known weakness / gap |
|---|---|---|---|
| 1 | Kumar et al., *Scaling Laws for Precision*, arXiv 2411.04330 (ICLR 2025 oral). https://arxiv.org/abs/2411.04330 | Precision-aware scaling laws. PTQ degradation grows with training data, and low-precision training lowers "effective parameters". | The optimizer isn't stated on the abstract page. The data-driven PTQ claim was later attributed to LR schedules (row 7). |
| 2 | Sun et al., *Scaling Laws for Floating-Point Quantization Training* (Capybara), arXiv 2501.02423 (ICML 2025). https://arxiv.org/html/2501.02423v3 | FP scaling law over exponent, mantissa and block size. Gives a "critical data size" beyond which low-precision training gets worse. | AdamW only. Simulated quantization (QPyTorch). Fits only up to 679M. |
| 3 | Castro et al., *Quartet: Native FP4 Training Can Be Optimal*, arXiv 2505.14669. https://arxiv.org/html/2505.14669v4 | All linear layers in MXFP4. Hadamard + QuEST forward, RTN backward. Uses a scaling-law framing (parameter vs data efficiency). | Accuracy results only up to 200M. Kernels are Blackwell-only. |
| 4 | Panferov et al., *Quartet II* (MS-EDEN), arXiv 2601.22813 (ICML 2026). https://arxiv.org/html/2601.22813 | Unbiased NVFP4 backward with more than 2x lower error than stochastic rounding. 1.9B/38B-token runs. Blackwell kernels. | The optimizer is named only for the B200 OLMo2 runs (AdamW). No optimizer comparison. NVFP4 hardware only. |
| 5 | NVIDIA, *Pretraining LLMs with NVFP4*, arXiv 2509.25149. https://arxiv.org/html/2509.25149v2 | 12B model on 10T tokens in NVFP4: RHT on wgrad, 16x16 weight scales, SR on gradients, about 15% of layers in BF16. | The loss gap widens from about 1% to 1.5% during LR decay. Coding lags. Not all layers can go to FP4. |
| 6 | Agrusa et al., *What Matters for NVFP4 Training?*, arXiv 2610.24343 (ICML 2026 AdaptFM workshop). https://arxiv.org/pdf/2610.24343 | Compares NVFP4 recipes up to 8B dense and 30B-A3B MoE ("Mosaic NVFP4"). | **AdamW only.** Rankings only settle after about 150B tokens, so short ablations mislead. |
| 7 | Catalan-Tatjer, Ajroldi, Geiping, *Training dynamics impact PTQ robustness*, arXiv 2510.06213 (ICLR 2026). https://arxiv.org/html/2510.06213v2 | **LR decay, not data scale, drives PTQ degradation.** Higher peak LR, weight decay and weight averaging (LAWA) help. Linked to sharpness and Hessian trace. | **No Muon** (AdamW-style only). Controlled runs only up to 160M. GPTQ-centric. |
| 8 | Vlassis, Ashkboos, Volkova, Hoefler, Alistarh, *Beyond Outliers: A Study of Optimizers Under Quantization*, arXiv 2509.23500 (ICLR 2026). https://arxiv.org/html/2509.23500v2 | 6 optimizers, 50M-1.5B, W4A4. **Muon is best in full precision but degrades the most under PTQ. Shampoo is the most robust in PTQ and QAT.** Outlier metrics (kurtosis, MMR) don't predict PTQ. The propagated-error metric R_L does. | Diagnosis only: **no fix.** RTN PTQ and QuEST QAT only. 4-bit only. Gain analysis covers linear layers only. A secondary summary (papernotes, opened) says the authors point to gain-constrained optimizers as a future direction. That is not verified in the paper text I read. |
| 9 | Park et al., *Outlier-Safe Pre-Training (OSP)*, arXiv 2506.19697. https://arxiv.org/html/2506.19697v1 | Muon + single-scale RMSNorm + embedding projection give a 1.4B model with no activation outliers, and much better 4-bit scores than Adam. | **Conflicts with row 8** (low kurtosis doesn't imply robustness). Muon's effect isn't separated from the architecture changes. FP accuracy is lower (44.4 vs 45.9). Single scale. |
| 10 | Dremov, Grangier, Katharopoulos, Hannun (Apple), *Compute-Optimal QAT*, arXiv 2509.22935 (ICLR 2026). https://arxiv.org/html/2509.22935v2 | The optimal QAT fraction grows with compute. Gives a loss law over size, FP/QAT tokens and bits. Proposes cooldown+QAT fusion. | Fusion gives mixed results at 1-2 bits. Future work says the "relation to pretraining precision" is unknown. The optimizer is not varied. |
| 11 | Liu et al., *ParetoQ*, arXiv 2502.02631 (NeurIPS 2025). https://arxiv.org/html/2502.02631v2 | Unified 1-4-bit QAT. Finds a learning transition between 2 and 3 bits, and a ~90/10 FP/QAT budget split. | AdamW only. Sub-4-bit conclusions depend on the setup. |
| 12 | Tabesh et al., *CAGE*, arXiv 2510.18784. https://arxiv.org/html/2510.18784v2 | Curvature-aware correction to STE that reuses Adam's second moment. W3A3 CAGE beats W4A4 QuEST. Also reports gains on top of Muon, Shampoo and SOAP at 50M. | Up to 800M only. Hyperparameter-sensitive. |
| 13 | Kwun et al. (Kakade), *LOTION*, arXiv 2510.08757 (NeurIPS 2025). https://arxiv.org/html/2510.08757v1 | Smooths the quantized loss with randomized-rounding noise, giving a Gauss-Newton regularizer. | Uses Adam's empirical Fisher (no Muon analogue). Weights only. Up to 300M. |
| 14 | Gupta et al. (Nubank), *Effective Quantization of Muon Optimizer States* (8-bit Muon), arXiv 2509.23106 (ICLR 2026). https://arxiv.org/html/2509.23106v3 | 8-bit linear-quantized Muon momentum matches FP32 Muon. Proves Muon/SGD are linear-quantization-safe and Adam is not. | Theory uses the exact polar factor. |
| 15 | Su et al., *MuonQ* (4-bit Muon states), arXiv 2605.11396. https://arxiv.org/pdf/2605.11396 ; Wu et al., *4-bit-Muon-GRASP* (ICLR 2026). https://iclr.cc/virtual/2026/poster/10008183 | 4-bit Muon states that preserve the top singular subspace. | Done; this direction is closed (see the kills). |
| 16 | Nikdan et al., *ECO: quantized training without master weights*, arXiv 2601.22101. https://arxiv.org/abs/2601.22101v1 | Error feedback into momentum replaces the FP32 master weights. | Done. |
| 17 | Lu and Zhang, *What the Loss Curve Misses: FP4 Pretraining Slows Rare Facts*, arXiv 2611.12832 (Nov 2026). https://arxiv.org/pdf/2611.12832 | NVFP4 needs 1.3-1.5x more exposures for rare facts, while the loss gap is only 0.5-2%. Backward-pass noise reduces Adam's SNR. **Run on one RTX 4090 (emulated).** | **AdamW only. Muon is named as future work.** Up to 100M parameters and 1B tokens. |
| 18 | Ding et al., *Full-Stack FP4*, arXiv 2607.04422. https://arxiv.org/html/2607.04422 | NVFP4 framework that includes Newton-Schulz ("Root"/Muon) iterations run in NVFP4. 3B/64B tokens with a 0.84% loss gap. | No controlled Muon-vs-AdamW comparison under FP4 GEMMs. |
| 19 | Yu et al., *StoSignSGD*, arXiv 2604.15416. https://arxiv.org/pdf/2604.15416 | Unbiased stochastic sign optimizer. Stable in FP8/FP4 where **AdamW and Muon diverge** (low-precision states). | Conflicts with row 14 (8-bit Muon is fine) and with row 20's theory. The regime (states vs GEMMs) matters. |
| 20 | Tang, Li, Zou, *Convergence of adaptive optimizers under FP quantization*, arXiv 2510.21314 (ICLR 2026). https://arxiv.org/html/2510.21314v1 | Theory: Muon tolerates relative quantization error of O(T^-1/2), stricter conditions apply to Adam, so Muon is "more tolerant". | Exact arithmetic (no FP8 GEMMs). Only CIFAR-scale experiments. |
| 21 | Volkova et al., *Q-PACE*, arXiv 2610.09183. https://arxiv.org/pdf/2610.09183 | Per-layer dynamic precision allocation during QAT with curvature coefficients. Uses Muon for most pretraining runs. | B200 formats. Some results are single-seed. |
| 22 | Huang (NVIDIA), *How Much Orthogonalization Does Muon Need?*, arXiv 2606.00371 ; Magakyan et al., *Spectral Scaling Laws of Muon*, arXiv 2606.04058 | Approximate polar factors work as well as exact SVD. Newton-Schulz leaves small singular values unnormalized, following layer-wise power laws. | Relevant for designing spectral-shrinkage variants (Topics 1-2). |
| 23 | Khona et al. (NVIDIA), *SOAP, Muon, and Beyond*, arXiv 2607.20548. https://arxiv.org/pdf/2607.20548 | Muon/SOAP beat AdamW at multi-billion scale. An appendix trains with MXFP8 + Muon for 1T tokens with a small gap. | Notes that BF16 Newton-Schulz creates a "noise floor" hiding small singular values, and calls this open. |

Other relevant pages that were opened and used: Sharpness-aware Muon (SOMA), arXiv 2610.32465 (Muon PTQ only "moderately" improved). AMUSE (Muon + schedule-free averaging; Muon amplifies noise in dominant high-curvature directions), arXiv 2605.22432. Spectrally Targeted Muon, arXiv 2610.10965. *Denoise First, Orthogonalize Later*, arXiv 2606.03899. Muon^p, arXiv 2606.13867. MuonEq, arXiv 2603.28254. Muown, arXiv 2605.10797. NuMuon, arXiv 2603.03597. *Clarifying Shampoo*, arXiv 2602.09314 (Shampoo is "time-averaged semi-orthogonal"). *When Flat Minima Fail* (INT4 collapse after FP32 convergence, Pythia-160m), arXiv 2604.15167. *Mapping the Schedule x Bit-Width Boundary in Sub-100M QAT* (Muon, null result), arXiv 2605.25966. *Mixed Precision Scaling Laws*, arXiv 2610.17637 (AdamW only). *Delta-Matching* (FP8 attention), arXiv 2609.37852. ResQAdam, arXiv 2611.08924. StableQAT, arXiv 2601.19320. JacQuant, arXiv 2605.25469. Q-MINO, arXiv 2610.00738. *Scheduling Weight Transitions for QAT*, arXiv 2404.19248. *Can Muon Fine-tune Adam-Pretrained Models?* (ICML 2026, PMLR v306). *Does Muon's Pretraining Advantage Survive Fine-Tuning?* (OPT 2026 workshop). *Parameter Golf: What Really Works?*, arXiv 2607.01517. modded-nanogpt README (record: 3.28 val loss in under 330M tokens on 8xH100).

Caution: arXiv 2601.09865 ("Muon-optimized distillation and quantization") carries a v2 correction notice. Both of its arms actually ran AdamW, so **its Muon claims must not be cited as evidence.**

---

## 2. Candidate topics

### Topic 1 (best pick): Fixing Muon's quantization tax. Where the fragility forms, and a cooldown-stage optimizer fix

**(a) Gap and evidence.**
- Beyond Outliers (2509.23500, ICLR 2026) finds that Muon gives the best full-precision accuracy but the largest W4A4 PTQ drop, and that Shampoo is the most robust in PTQ and QAT. The authors trace this to the highest linear-layer gain (propagated error, measured by R_L). They propose no fix.
- OSP (2506.19697) claims the reverse at 1.4B: Muon-based pretraining gives better 4-bit models. But it bundles Muon with two architecture changes, and Beyond Outliers shows that low kurtosis, OSP's own metric, doesn't predict PTQ quality. **This is an open conflict in the literature.**
- Catalan-Tatjer et al. (2510.06213) show that PTQ error under AdamW-style training rises *during LR decay* and is tied to sharpness. Separately, AMUSE (2605.22432) shows that Muon amplifies noise along dominant high-curvature directions, and a WSD study (2601.09000, AdamW) finds that sharpness rises during cooldown. Together these predict that **Muon's extra fragility may form mainly in the cooldown**. Nobody has tested this.
- SOMA (2610.32465), a sharpness-aware Muon, gave only small PTQ gains (none on nanoGPT 124M). So naive SAM is not the answer.

**(b) Closest work, and what it does not do.**
- 2509.23500: diagnoses the fragility. No fix, no localization in time, RTN/QuEST only.
- 2506.19697: architecture + Muon. Muon is not isolated, and the method is not cooldown-specific.
- 2510.06213: LR decay as the driver, with LAWA as a fix. **No Muon**, controlled runs only up to 160M.
- 2610.32465: SAM inside Muon. Modest effect. Not aimed at gain.
- 2605.22432 (AMUSE) and 2610.10965 (Spectrally Targeted Muon): optimizer variants whose quantized behavior was never measured.

**(c) Proposed method (concrete).** "Q-cooldown for Muon". Keep Muon in the stable phase, which is where its full-precision advantage comes from, and change only the WSD decay phase. Candidate mechanisms, to be ablated:
1. **Annealed soft-polar map.** Replace `polar(M) = M (MᵀM)^(-1/2)` with `M (MᵀM + τ_t² I)^(-1/2)`, with τ_t ramped from 0 toward the bulk singular value during the decay. This moves the update continuously from Muon toward normalized momentum-SGD, so the final steps stop inflating weak directions while the dominant ones settle. It can be implemented with Newton-Schulz-style iterations on a shifted Gram matrix, which 2610.10965 already shows is SVD-free. A rank-k power-iteration fallback, as in MuonQ/GRASP, also works.
2. **Averaged-iterate cooldown.** No LR decay: Muon at constant LR, with EMA/LAWA or schedule-free averaging over the last 20%. This tests the 2510.06213 recipe under Muon.
3. **Optimizer handoff at cooldown.** Muon stable phase, then Shampoo-lite (one-sided Kronecker accumulation) or AdamW for the decay. This tests whether Shampoo's robustness can be "bought" cheaply at the end.
4. **Gain-penalized cooldown (backup).** Add λ·R̂_L to the loss during decay. R̂_L is a forward-only estimate: the relative output change under injected per-group rounding noise, two forwards every k steps, like the Q-PACE noise probe. This is close to LOTION or noise-injection QAT, so it is the least novel arm.

**(d) Why it could beat the baselines.** If the fragility forms in cooldown, a cooldown-only change keeps Muon's stable-phase speed while removing the high-gain end state. That would give a model with *Muon-level full-precision loss and Shampoo/AdamW-level INT4/W4A4 loss*, which the Beyond Outliers scaling fits do not have. Baselines: AdamW, Muon (standard WSD), Muon+LAWA, SOMA, and Shampoo/SOAP if compute allows. Metrics: full-precision val loss, the quantized-minus-FP loss gap for INT4 weight-only RTN g128, GPTQ-W4, W4A4 RTN, and Hadamard-rotated W4A4 RTN, plus R_L, the Hutchinson Hessian trace, and zero-shot tasks (HellaSwag, PIQA, ARC-e).

**(e) Compute.** GPT-2 small (124M) on FineWeb-Edu at about 2B tokens with WSD and 20% decay. By my estimate (not measured), that takes about 3-4 h per run on an RTX 4090 and about 2-3 h on an A100. The key saving: **every cooldown arm branches from one shared stable-phase checkpoint**, so each extra arm costs only about 400M tokens (about 40-60 min). A free T4 can run 124M at about 0.5-1B tokens in fp16, which is enough for the localization test, but it is slow (my estimate: 8-10 h per 1B tokens) and has no bf16. GPT-2 medium (350M) on an A100 for a scale check costs 2 runs per 8-9 h session.

**(f) Scoop risk: medium-high.** The ISTA / Red Hat AI group (Alistarh: Beyond Outliers, CAGE, Quartet, Q-PACE) owns this question and has the follow-up in view. Geiping's group (Tübingen) did the LR-decay paper and Muon fine-tuning work. Korea University (OSP) may extend to Muon ablations. Mitigation: the **cooldown-localization result is a fast, distinct contribution**. Publish it at a workshop quickly.

**(g) Venue.** First an efficiency workshop (ES-FoMo or WANT at ICML 2027, or ENLSP at NeurIPS 2027; dates not verified). Then ICML/NeurIPS 2027 main, or TMLR, if the fix holds at 350M-760M with multiple seeds. A clean "it forms in cooldown, here is a free fix" result fits a main-track efficiency paper.

---

### Topic 2 (runner-up): Muon under FP4 GEMMs. Does orthogonalization amplify the quantization noise floor? Noise-calibrated spectral shrinkage

**(a) Gap and evidence.**
- Every mechanistic FP4-training study found uses **AdamW only**: the rare-facts paper (2611.12832, "Muon as future work"), Mosaic NVFP4 (2610.24343), Mixed-Precision Scaling Laws (2610.17637) and Capybara (2501.02423).
- The evidence on Muon conflicts. Theory (2510.21314) says Muon is *more* tolerant of quantization error. StoSignSGD (2604.15416) reports Muon *diverging* under FP8/FP4 low-precision states. 8-bit Muon states are fine (2509.23106). NVIDIA reports MXFP8 + Muon working for 1T tokens, but flags a BF16 Newton-Schulz "noise floor" as an open problem (2607.20548).
- Mechanism tension: momentum filters noise before orthogonalization (2606.03899), but orthogonalization equalizes all singular directions, so an isotropic FP4 gradient-noise floor in the tail would get the same step size as the signal. A clear, falsifiable prediction separates the two views.

**(b) Closest work, and what it does not do.** 2611.12832 has the same setup (4090 emulation, exposure-controlled facts) but runs AdamW only. 2607.04422 runs Muon in NVFP4 but makes no controlled optimizer comparison. 2604.15416 covers low-precision *states*, not GEMM noise, and proposes a new sign optimizer. 2510.21314 is theory in exact arithmetic. 2610.10965 and 2606.13867 offer shrinkage or thresholding families with no noise calibration and no quantization.

**(c) Proposed method.** "Noise-floor Muon". Use the soft polar map `M (MᵀM + τ² I)^(-1/2)`, as in Topic 1, but **set τ online from the quantization noise**. Every k steps, compute the weight gradient of one micro-batch twice, with two independent stochastic quantizations (or once in FP4 and once in BF16 on a slice). Their difference gives the per-matrix noise variance σ_q². The momentum's noise floor is then about σ_q·√(n(1−β)/(1+β)). Set τ to that floor. Directions below it are damped rather than inflated to unit size. The extra cost is about one micro-batch every k steps.

**(d) Why it could beat the baselines.** If the amplification hypothesis holds, plain Muon's FP4-vs-BF16 gap should exceed AdamW's, and calibrated shrinkage should close part of it, especially for rare-fact exposure cost, which is the metric the loss curve misses. Baselines: AdamW+FP4, Muon+FP4 (NVIDIA recipe and Quartet-II-style unbiased backward), Muon with untuned fixed τ, Muon^p. Metrics: loss-gap ratio to BF16, the exposure-controlled recall curve (synthetic biographies, as in 2611.12832), and the momentum spectrum below the floor.

**(e) Compute.** Emulated NVFP4/MXFP4 fake-quant in PyTorch runs on any GPU. 2611.12832 ran 12M-100M models up to 1B tokens on one 4090. My estimate is that emulation costs about 2-3x the bf16 time, so a 2x2 design (optimizer x precision) at 60-124M and 0.5-1B tokens fits one or two 8-9 h 4090/A100 sessions. A T4 is too slow and lacks bf16, so it suits only the smallest sanity runs. Real FP4 throughput needs a Blackwell card (an RTX 5090 rental) and is not required for the science.

**(f) Scoop risk: medium.** The rare-facts authors list Muon as future work. ISTA and NVIDIA FP4 groups could add an optimizer axis to their studies.

**(g) Venue.** WANT or ES-FoMo (workshop) first. With the method plus a mechanism, ICLR/ICML main or TMLR.

---

### Topic 3: The optimizer for the QAT phase of a Muon-pretrained model (2-4 bit), with bin-relative update control

**(a) Gap.** Compute-optimal QAT (2509.22935) and ParetoQ (2502.02631) use one optimizer throughout (AdamW), and Beyond Outliers uses the same optimizer for pretraining and QAT. "Can Muon Fine-tune Adam-Pretrained Models?" (ICML 2026) shows that an optimizer *mismatch* damages pretrained knowledge, with damage growing with update size. Nobody has measured Muon-pretraining followed by QAT with Muon, AdamW or Shampoo, even though Muon-pretrained models are now common.

**(b) Closest work.** 2509.23500 (same-optimizer QAT, from scratch); 2605.10468 / PMLR v306 (mismatch in fine-tuning, not QAT); 2404.19248 (controls the quantized-weight transition rate; vision only, SGD/Adam, no Muon or LLMs); 2510.18784 CAGE (STE correction on top of any optimizer, 50M).

**(c) Method.** "Bin-normalized Muon for QAT". Rescale each row's orthogonalized update by its quantizer scale s_row (from LSQ/SEQ), so every row moves the same fraction of a quantization bin. Add a transition-rate target in the spirit of 2404.19248 to anneal the step size in place of the LR.

**(d) Baselines and metrics.** AdamW-QAT, Muon-QAT, ParetoQ recipe, CAGE. Metrics: 2/3/4-bit val loss, flip rate, oscillation count, zero-shot tasks.

**(e) Compute.** Pretrain 124M with Muon (reusing Topic 1's checkpoint), then run 10-20% of tokens of QAT per arm, about 30-60 min each on a 4090. Fine-tuning QAT of a 0.5B Muon-pretrained open model is possible on an A100 80GB. Moonlight-class Muon-trained checkpoints exist, but suitable small ones need checking (not checked).

**(f) Scoop risk: low-medium.** It is somewhat incremental, and the effect size is unknown.

**(g) Venue.** Workshop (ENLSP, ES-FoMo) or TMLR.

---

### Topic 4 (lower priority): Muon-aware compute-optimal QAT allocation

Dremov et al. (2509.22935) fit the optimal QAT fraction with one optimizer. Their future work names pretraining precision as unknown, and the optimizer is never varied. Beyond Outliers fits per-optimizer QAT parameter efficiency only at a Chinchilla budget and 4 bits. The question: does Muon shift the optimal QAT fraction or the best bit width? It is incremental, and fitting a law needs many runs (about 20-40 small runs, i.e., several 8-9 h sessions), with medium scoop risk (Apple, ISTA). Do it only as a side result of Topics 1 and 3.

---

## 3. Ranking (scripted) and council critique

Weighted matrix from `evaluate_matrix.py` (research-ideation skill). Criteria, with weights: gap evidence 3, novelty margin 3, cheap falsifiability 3, chance to beat SOTA 2, scoop risk 2 (lower is better). The ratings are my judgments, not measurements.

| Topic | Score (0-100) | Rank range under ±10% weight changes |
|---|---:|---|
| T1 Fix Muon's quantization fragility | 69.2 | 1-1 |
| T2 Muon under FP4 GEMMs | 67.3 | 2-2 |
| T3 QAT optimizer handoff | 59.6 | 3-3 |
| T4 Muon-aware compute-optimal QAT | 34.6 | 4-4 |

Novelty check with `overlap_matrix.py` (novelty-prior-art-check skill):
- T1: closest work is 2509.23500. Script verdict: **partially-novel**.
- T2: closest work is 2611.12832. Script verdict: **partially-novel**.
- The script reported "high" confidence for both. **I downgrade both to medium**, because all three "sources" in the log ran through one web search engine plus page fetches, and the OpenAlex, Semantic Scholar and arXiv APIs could not be queried.

Strongest objection to each top idea (simulated devil's-advocate views, not real reviewers):
- **T1.** Muon's fragility in 2509.23500 was measured with W4A4 RTN on OLMo2 at a Chinchilla budget. It might vanish under GPTQ, weight-only INT4 or Hadamard rotation, which would make the "tax" irrelevant in practice. *Response:* the first experiment measures all four quantizers. If Muon's extra gap disappears under rotation and GPTQ, report that (it is still a useful negative result) and pivot to Topic 2.
- **T2.** The FP4-vs-BF16 gaps are only about 1-2% of loss, so an optimizer-by-precision interaction needs several seeds. An unbiased backward (MS-EDEN) may also shrink the noise enough that shrinkage doesn't matter. *Response:* use the exposure-cost metric, which 2611.12832 shows is more sensitive than loss, run 3 seeds at 60M first, and pre-register the prediction direction.
- **T3.** The effect may be small, and the topic reads as an empirical study rather than a "crack". *Response:* bundle it as a section of T1, using the same checkpoints.

---

## 4. Recommendation and first concrete experiment

**Pick Topic 1**, and keep Topic 2 as the pivot. They share code (a nanoGPT-style Muon trainer, fake-quant utilities, a soft-polar Newton-Schulz routine) and checkpoints.

**Experiment 1: "Where does Muon's quantization tax form?"** (one 8-9 h session on a rented RTX 4090 or A100)
- **Model and data:** GPT-2 small, 124M (12L/768d, RMSNorm pre-LN, RoPE; no QK-norm in the main arm, since normalization choices affect outliers), GPT-2 tokenizer, FineWeb-Edu 10B sample. Train on 2B tokens with WSD (warmup 1%, stable to 80%, linear decay over the last 20%).
- **Arms:** (A) AdamW with a tuned LR (short 3-point LR sweep at 200M tokens first). (B) Muon on hidden matrices (Polar Express or 5-step Newton-Schulz, Nesterov, momentum 0.95), with AdamW for embeddings, head and scalars. Same token budget and batch size (about 0.5M tokens).
- **Checkpoints:** every 10% in the stable phase, and every 2.5% in the decay.
- **Quantized evaluation at each checkpoint:** INT4 weight-only RTN (g128), GPTQ-W4 (g128, 128 calibration sequences), W4A4 RTN, and Hadamard-rotated W4A4 RTN. Record the val-loss gap on FineWeb-Edu held-out data and WikiText-2, plus R_L, the relative output change at the final layer under quantization (the 2509.23500 metric), and the Hutchinson Hessian trace on 3 layers.
- **Hypothesis H1 and falsification rule:** if Muon's extra gap (gap_Muon − gap_AdamW) at the end of the stable phase is at most one third of its value at the end of training, the tax forms in cooldown, so go to Experiment 2. If not, the tax forms in the stable phase. In that case, try the stable-phase variants instead (MuonEq row normalization, Muown row-norm control, a one-sided Shampoo mix) and keep the gain measurements.
- **Expected runtime:** about 3-4 h per arm on a 4090 (about 2-3 h on an A100), plus about 30-45 min of quantized evaluation. Both arms fit one session. These numbers are my estimates and have not been measured.

**Experiment 2 (next session):** branch four cooldowns from Muon's 80% checkpoint, 400M tokens each: standard decay, constant-LR + EMA/LAWA, annealed soft-polar (τ ramp), and AdamW-handoff decay. Success criterion: at least 50% reduction of Muon's extra INT4/W4A4 gap at a full-precision val-loss cost of 0.01 nats or less. Then repeat the winner with 3 seeds and at 350M on an A100.

---

## 5. Killed ideas (and who already did them)

| Idea | Killed by |
|---|---|
| 8-bit / 4-bit Muon optimizer states | 2509.23106 (8-bit Muon, ICLR 2026); MuonQ 2605.11396; 4-bit-Muon-GRASP (ICLR 2026) |
| Low-precision (FP8/FP4) Newton-Schulz for Muon | Full-Stack FP4 Q-Root, 2607.04422; cubic5, 2606.00371; layer-wise NS laws, 2606.04058 |
| Removing FP32 master weights in quantized training | ECO, 2601.22101 |
| New STE replacement for LLM QAT (generic) | Crowded: CAGE 2510.18784, LOTION 2510.08757, StableQAT 2601.19320, JacQuant 2605.25469, Q-MINO 2610.00738 |
| Compute-optimal QAT fraction, cooldown+QAT fusion | Dremov et al. 2509.22935 (ICLR 2026) |
| Schedule x bit-width interaction in small QAT | Thomassen 2605.25966 (null result, Muon, 15M-350M) |
| Outlier-free pretraining via Muon + normalization | OSP 2506.19697 |
| A plain benchmark of optimizers under PTQ/QAT | Beyond Outliers 2509.23500 (ICLR 2026). Also SOMA 2610.32465 for Muon variants under AWQ |
| Sign-based or low-memory optimizers that survive FP4 states | StoSignSGD 2604.15416; ResQAdam 2611.08924 (QAT memory) |
| NVFP4 recipe engineering (scales, RHT, unbiased rounding) | Quartet II 2601.22813, Mosaic NVFP4 2610.24343, NVIDIA 2509.25149, TetraJet-v2 2510.27527 (not opened). These need Blackwell and very long runs, and ISTA/NVIDIA dominate |
| Precision scaling laws with mixed forward/backward precision | 2610.17637; Quartet 2505.14669; Capybara 2501.02423; linear-regression theory 2602.19241 |
| Optimizer mismatch in fine-tuning | PMLR v306 (ICML 2026, "Can Muon fine-tune Adam-pretrained models?"); OPT 2026 workshop paper |
| Ternary/BitNet training with Muon as a novelty | Already common in the Parameter Golf community (PR page opened); a 2026 analysis (2607.01517) finds ternary/binary hurt there. Spectra/TriLM (2407.12327, not opened) |
| "Muon models quantize better" claim from 2601.09865 | Withdrawn by its own correction notice (both arms ran AdamW) |

---

## 6. Search log (summary)

- Query themes: Muon+quantization robustness, Muon+QAT, STE alternatives, Quartet/NVFP4/MXFP4 recipes, low-precision Newton-Schulz, low-bit optimizer states, precision scaling laws, LR decay and PTQ, Muon cooldown/averaging, Muon+FP4/FP8 noise, ternary/BitNet+Muon, the Parameter Golf writeup, optimizer mismatch, QAT schedules and oscillation, Lipschitz/gain constraints, modded-nanogpt status.
- Not checked: OpenReview reviews; the full text of long papers past the first ~100k characters (noted per paper); non-English work; papers posted after the search engine's index; GitHub issue threads.
- Sources that failed: OpenAlex, Semantic Scholar and arXiv API calls from the shell (blocked in this environment).

---

## 7. Skills used

| Skill (KalarisLabs research-agent-skills) | Used for |
|---|---|
| `literature-review` | Search-boundary statement, citation discipline (cite only opened pages; mark "not opened"), "not found in the searches reported" wording, limits section |
| `research-ideation` | Diverge/converge workflow; **ran `evaluate_matrix.py`** for the weighted ranking with weight-sensitivity analysis; devil's-advocate objection for each top idea |
| `hypothesis-generation` | Framed H1 with a falsification rule, rival explanations (stable phase vs cooldown; quantizer-specific artifacts) and discriminating predictions (Topic 2's direction of effect) |
| `novelty-prior-art-check` | Split each top idea into problem/method/data/claim; **ran `overlap_matrix.py`** on hand-built matrices for T1 and T2 (verdict partially-novel; confidence manually lowered to medium because the APIs were blocked). `search_sources.py` could not run because of the API block |
| `nanogpt` | Sizing GPT-2-124M/350M single-GPU runs, OOM and throughput levers, smoke-run-first procedure |
| `ml-training-recipes` | Chinchilla token budgets (about 20 tokens/param), Muon + AdamW hybrid parameter groups, WSD and branching cooldowns, bf16 vs fp16 (T4) choices |
