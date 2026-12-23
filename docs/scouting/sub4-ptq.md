# Sub-4-bit PTQ of LLMs: scouting report

Search date: 2026-12-23. Scout: sub-area "sub-4-bit post-training quantization (PTQ) and close relatives".
Search boundary: about 40 WebSearch queries and about 45 WebFetch page opens (arXiv abs/html/pdf, PMLR, IJCAI, ACL Anthology, NeurIPS/ICML virtual pages). arXiv/OpenAlex/Semantic Scholar APIs were not used (blocked from the shell). Every paper cited below was opened with WebFetch unless marked "not opened". Claims about a paper come from the page text that was read (sometimes only the first ~100k characters of long HTML pages; noted where it matters). Novelty statements mean "not found in the logged searches", never "nobody has done it".

Bottom line first: this sub-area is one of the most crowded in ML right now. Almost every "obvious" crack of GPTQ (error propagation, randomized/beam rounding, token-weighted Hessians, reasoning-domain calibration, nested Matryoshka bits, NVFP4 scales, per-layer transform choice) already has one or more 2025-2026 papers. Two gaps survived the novelty check well enough to recommend, both cheap to test on a T4 or a 4090.

---

## 1. Landscape (2024-2026), with known weaknesses

### GPTQ-family rounding and error propagation (very crowded)
| Paper | What it does | Known weakness / gap |
|---|---|---|
| GPTAQ (Li et al., ICML 2025) [arXiv 2504.02692](https://arxiv.org/abs/2504.02692v3) | "Asymmetric calibration": match each quantized layer to the full-precision output, closed form, ~20 lines over GPTQ | Still a layer-wise L2 proxy; abstract gives no numbers |
| QEP (Arai and Ichikawa) [arXiv 2504.09629](https://arxiv.org/html/2504.09629v3) | Propagates upstream quantization error into each layer's objective; plug-in for GPTQ/AWQ/QuIP/RTN; big INT2 gains | Propagation strength alpha is hand-set (1/2); learning it is left as future work; calibration-data sensitive |
| CAE, "Rethinking Residual Errors..." (Li et al., Apr 2026) [arXiv 2604.07955](https://arxiv.org/html/2604.07955) | Fixes within-layer target drift in GPTQ/GPTAQ compensation | Peak calibration memory 3x for 70B; SpinQuant pipelines collapse at 2-bit on 70B |
| Qronos (ICLR 2026) [arXiv 2505.11695](https://arxiv.org/abs/2505.11695v2) | Alternates error correction and diffusion; Cholesky-based; beats prior adaptive rounding on Llama-3 | Layer-wise objective only |
| Provable PTQ: OPTQ and Qronos (Zhang, Zhang, Colbert, Saab) [arXiv 2508.04853](https://arxiv.org/html/2508.04853v2) | First quantitative error bounds for GPTQ/Qronos; justifies norm-descending order and lambda choice | Bounds are on layer error, not perplexity |
| GPTQ = Babai's nearest plane (ICLR 2026 / NeurIPS 2025 listing) [arXiv 2507.18553](https://arxiv.org/html/2507.18553v2) | GPTQ back-to-front equals Babai without LLL; clipping-free variants; order analysis | Lattice reduction (LLL/BKZ) not imported; order section not read in full |
| OJBKQ (Wang, Zhao, Lu, Gu, Chang; IJCAI 2026) [arXiv 2602.08376](https://arxiv.org/html/2602.08376), [IJCAI PDF](https://www.ijcai.org/proceedings/2026/0264.pdf) | Box-constrained ILS view; K randomized Klein-Babai candidates; joint FP/quantized target | No weight permutation/act-order; mu, lambda, K fixed across layers; modest gains |
| SNRQ / K-SNRQ (Cha et al.) [arXiv 2602.05902](https://arxiv.org/html/2602.05902v1) | Interpolates symmetric/asymmetric calibration; successive rounding with beam search | Best alpha model-dependent; non-monotone in K at 2-bit |
| G2PTQ (Liu et al., Sep 2026) [arXiv 2609.31009](https://arxiv.org/pdf/2609.31009) | Exact gradients + Hessian, block-wise MSE and final-block KL, trust region | Needs backward passes, more memory and calibration data |
| GuidedQuant (ICML 2025) [arXiv 2505.07004](https://arxiv.org/html/2505.07004v4) | End-loss-gradient (Fisher) weighting of layer error, grouped over output channels; plugs into QTIP, SpinQuant, LNQ | Ignores cross-layer terms; group averaging approximation |
| H_Z-PTQ, unified Hessian-guided PTQ (Qualcomm) [arXiv 2610.40345](https://arxiv.org/pdf/2610.40345) | KL quadratic expansion, Output-Kronecker Fisher; jointly optimizes transforms, scales, rounding, clipping | Approximation stack; extra calibration cost |
| KRONQ (COLM 2026) [arXiv 2607.07964](https://arxiv.org/pdf/2607.07964) | Kronecker Hessian (input x output-gradient covariance), bidirectional incoherence, mixed-precision score | Online transform reversal at inference; backward pass at calibration |
| YAQA, Model-Preserving Adaptive Rounding (ICML 2026) [PMLR](https://proceedings.mlr.press/v306/tseng26b.html) | Kronecker-factored end-to-end Hessian sketches; ~30% lower error than GPTQ/LDLQ | Heavier calibration |
| DRQ, distributionally robust refinement (Zhao et al.) [arXiv 2610.11226](https://arxiv.org/pdf/2610.11226) | Shows lower reconstruction loss can hurt; refines integer codes against a worst-case perturbation of the activation second moment | Robustness is over a moment-matrix ball, not over calibration domains; WikiText-2 only calibration |
| SARQC (same group) [arXiv 2605.05693](https://arxiv.org/html/2605.05693) | Saliency-weighted weight-drift regularizer in GPTQ-style solver | Layer-wise; no domain shift study |

### Vector / trellis / lattice and theory (2-bit race, compute-heavy)
| Paper | What it does | Weakness |
|---|---|---|
| QTIP (Tseng et al., NeurIPS 2024) [arXiv 2406.11235](https://arxiv.org/abs/2406.11235v4) | Trellis-coded quantization with incoherence processing | Kernel complexity; still the 2-bit bar others chase |
| WaterSIC (Lifar, Savkin, Ordentlich, Polyanskiy; ICML 2026) [PDF](https://people.lids.mit.edu/yp/homepage/data/2026_watersic.pdf) | Per-column reverse water-filling spacing + successive interference cancellation + entropy coding; within 0.255 bit of the limit | Entropy-coded bitstreams not benchmarked for speed; layer-wise L2 objective |
| "How much does random rotation help GPTQ?" (Li, Nov 2026) [arXiv 2611.01669](https://arxiv.org/pdf/2611.01669) | Sharp worst-case rate gap for rotated GPTQ | Unexplained: act-order beats rotation on 27% of real layers |
| Leech-lattice VQ (Qualcomm) [arXiv 2603.11021](https://arxiv.org/pdf/2603.11021) | 24-d Leech lattice VQ + Spherical GPTQ | Kernel slower than QTIP; best results use scale finetuning |
| GSQ (Alistarh group, May 2026) [arXiv 2604.18556](https://arxiv.org/html/2604.18556) | Gumbel-softmax scalar grid assignment; strong 2/3-bit scalar | Still ~1.3-1.7 points behind QTIP at 2-bit |
| Proteus (ICML 2026) [PMLR](https://proceedings.mlr.press/v306/yang26ah.html) | Lookup-free trellis codes for 2-bit | Llama-2 focused |
| Beyond 4 Bits: data-centric PTQ (Microsoft, Oct 2026) [arXiv 2610.28537](https://arxiv.org/html/2610.28537v1) | At 2 bits, calibration mix and recovery data dominate generation quality (13-27 point swings) | Mixtures chosen by hand from a few predefined ratios; one domain pair |

### Rotation and FP4 formats
| Paper | What it does | Weakness |
|---|---|---|
| MR-GPTQ (Castro et al., ISTA/Red Hat) [arXiv 2509.23202](https://arxiv.org/html/2509.23202v2) | FP4-specific GPTQ with block rotations, MSE scales; QuTLASS kernels | Rotation can hurt NVFP4 under RTN |
| Four Over Six (4/6) [arXiv 2512.02010](https://arxiv.org/html/2512.02010v3) | Per-block choice of max 6 vs max 4 in NVFP4 | With GPTQ it makes things worse (gap to BF16 +34.6%); authors call fixing GPTQ future work |
| ScaleSweep (Lin and Wan) [arXiv 2606.07618](https://arxiv.org/pdf/2606.07618) | Bounded sweep over FP8 block-scale candidates (MSE/WMSE) | Scales fixed before GPTQ runs |
| SOAR (Yan et al.) [arXiv 2605.12245](https://arxiv.org/pdf/2605.12245) | Closed-form joint global/block scale optimization for NVFP4 | Calibration-free; small gains with GPTQ |
| AMD MXFP4 recipe study (Frumkin et al.) [arXiv 2611.32873](https://arxiv.org/pdf/2611.32873) | Rotation granularity x GPTQ/Qronos x scale rule across MXFP4/NVFP4 | Recipe spread rivals format gap; little reasoning evidence |
| Transforms survey, "Great Inversion" (Jokar, Aug 2026) [arXiv 2608.25188](https://arxiv.org/pdf/2608.25188) | Flattening vs energy compaction depends on allocation regime and format | Open: transform-rounding joint optimality, format co-design |
| Adaptive layer-wise transforms (Pham et al.) [arXiv 2511.17809](https://arxiv.org/html/2511.17809v1) | Per-layer choice of affine vs rotation (search or kurtosis heuristic) | Kurtosis link empirical |

### Reasoning models under PTQ (very active in 2026)
| Paper | Finding / method | Gap |
|---|---|---|
| Quantization Hurts Reasoning? (2504.04823) [arXiv](https://arxiv.org/html/2504.04823v2) | W4A16 near-lossless, W3 risky; GPTQ gains ~9.8 points from reasoning-domain calibration | W4A4 for reasoning "an open challenge" |
| Quantization Meets Reasoning (2505.11574) [arXiv](https://arxiv.org/html/2505.11574v3) | Errors start early; restore with ~332 DPO examples | Needs much larger teacher models |
| Meta: quantized models overthink (2606.00206) [arXiv](https://arxiv.org/pdf/2606.00206) | Quantization disturbs "wait/but" hesitation tokens; logit penalty fixes 12-23% length | Inference-time patch, fixed lambda |
| Extreme low-bit failure modes (2606.02011) [arXiv](https://arxiv.org/html/2606.02011) | 2-bit Qwen3: path-finding vs commitment failure; FP16 plan + loop rescue | GPTQ-only, two model sizes |
| RECAP (2610.15259) [arXiv](https://arxiv.org/pdf/2610.15259) | W4A4KV4 calibration on long self-generated trajectories, attention-read weighting | FlatQuant-based, W4A4 only |
| ParoQuant (ICLR 2026) [arXiv 2511.10645](https://arxiv.org/html/2511.10645v2) and LAQuant (NeurIPS 2026) [poster](https://neurips.cc/virtual/2026/poster/148865) | Pairwise Givens rotations (4-bit); one-layer lookahead loss (W3) for Qwen3-4B | AIME/GPQA numbers noisy |
| QWER (single author, Dec 2026) [arXiv 2612.01177](https://arxiv.org/pdf/2612.01177) | KL-weighted token Hessian for 3-bit reasoning, closed loop | Only shows KL reduction, not AIME recovery yet |
| RSQ (NeurIPS 2026) [arXiv 2503.01820](https://arxiv.org/html/2503.01820v1) | Attention-concentration token weights in the GPTQ Hessian after rotation | Hyperparameter-sensitive |
| FAQ (Alibaba) [arXiv 2601.11200](https://arxiv.org/html/2601.11200) and AYOT/ScaleQ-1.58 (Intel) [arXiv 2608.01078](https://arxiv.org/pdf/2608.01078) | Regenerated / self-generated reasoning calibration | Headline numbers in FAQ exceed table values |
| ReSET (2606.13233) [arXiv](https://arxiv.org/pdf/2606.13233) | Entropy-driven decoding temperature for NVFP4 reasoning | Decoding-side, not a quantizer |

### Calibration data, nesting, mixed precision, agents
- MaCa multi-length calibration (Samsung) [arXiv 2602.07465](https://arxiv.org/html/2602.07465); Calibrating Beyond English (EACL 2026) [arXiv 2601.18306](https://arxiv.org/html/2601.18306); Multilinguality after Quantization (AACL Findings 2026) [ACL](https://aclanthology.org/2026.findings-aacl.9/); TASA task-aware mixing (2607.00908) [arXiv](https://arxiv.org/html/2607.00908v1). All use fixed or searched mixtures, none a worst-domain objective.
- MatGPTQ (NeurIPS 2026) [arXiv 2602.03537](https://arxiv.org/html/2602.03537); BitNest nested self-speculation [arXiv 2610.02800](https://arxiv.org/pdf/2610.02800); OPQSpec acceptance-aware draft quantization [arXiv 2612.16478](https://arxiv.org/pdf/2612.16478).
- ScaleBITS (Meta) [arXiv 2602.17698](https://arxiv.org/pdf/2602.17698); NSDS data-free mixed precision [arXiv 2603.17354](https://arxiv.org/html/2603.17354v1).
- Agents: "Flat Score, Amplified Failures" [arXiv 2607.27275](https://arxiv.org/pdf/2607.27275) (4-bit doubles hallucinated tool calls in some cells; logit-margin story); "Compression Breaks Discipline" (NeurIPS 2026 SLM-Agents workshop) [page](https://neurips.cc/virtual/2026/171153). Empirical; no quantizer-side fix found.

Not opened (named from memory or snippets only, not used as evidence): QuaRot, SpinQuant, OSTQuant, FlatQuant, DuQuant, AQLM, PV-tuning, QuIP#, AWQ, OmniQuant, original GPTQ.

---

## 2. Candidate topics

Scores from the research-ideation script (`evaluate_matrix.py`; criteria: novelty 3, win plausibility 3, compute burden 2 (lower better), scoop risk 2 (lower better), cheap falsifiability 2): C1 68.8, C2 68.8 (rank 1-2 swap under ±10% weights), C3 56.3, C4 52.1. Ratings are my judgment; intervals overlap a lot. Novelty is "not found in the logged search" for all.

### C1. Minimax calibration: learning per-layer domain weights for the GPTQ Hessian (group-robust GPTQ)

(a) Gap, with evidence.
- GPTQ is the PTQ method most sensitive to calibration domain: ~9.8 points from reasoning vs WikiText calibration on reasoning models ([2504.04823](https://arxiv.org/html/2504.04823v2)); multilingual calibration changes GPTQ perplexity by up to 3.5 points while AWQ moves ~0.35 ([2601.18306](https://arxiv.org/html/2601.18306)); at 2 bits calibration mix swings generation by 13-27 points ([2610.28537](https://arxiv.org/html/2610.28537v1)).
- Every paper that mixes domains uses fixed ratios or a manual sweep: Microsoft reweights precomputed Hessians over predefined mixtures and asks users to compare a few by hand; Calibrating Beyond English lists "dynamic calibration selection based on quantization error signals" as future work; TASA picks a mixing ratio by activation-trace similarity to one target task.
- DRQ ([2610.11226](https://arxiv.org/pdf/2610.11226)) is "distributionally robust" but over a ball around one second-moment matrix from WikiText-2, and explicitly does not use groups. FAQ notes GPTQ-INT4 losing on MGSM after its calibration change, i.e., a calibration choice can trade one domain for another.

(b) Closest papers and what they do not do.
- Beyond 4 Bits (Microsoft, 2610.28537): reweights Hessians by hand-picked mixtures; no learned or worst-case weights; one domain pair.
- Calibrating Beyond English (2601.18306): fixed language mixtures; no optimization of the mixture.
- TASA (2607.00908): mixing ratio for one target task; fixed linear weighting of objectives; not minimax.
- DRQ (2610.11226): robustness over moment perturbations, single-domain calibration.
- MaCa (2602.07465): per-sample normalization across lengths; no domain weights.

(c) Method (concrete).
- Collect K calibration domains (e.g., English web, math CoT, code, Hindi/Hinglish text, tool-call traces; optionally position bins of long traces as extra "domains").
- For each linear layer, accumulate per-domain Hessians H_k = X_k X_k^T / n_k (one forward pass per domain, same total token budget as a single-domain baseline).
- Define relative domain error e_k(Q) = tr((W-Q) H_k (W-Q)^T) / tr(W H_k W^T).
- Solve min_Q max_k e_k with exponentiated-gradient on domain weights: start w uniform; repeat T=4-6 times: run GPTQ (or GPTAQ) with H = sum_k w_k H_k / tr(W H_k W^T); compute e_k; update w_k <- w_k exp(eta e_k), renormalize. Keep the iterate with lowest max_k e_k.
- Framing: in the continuous relaxation the problem is convex in (W-Q) and linear in w, so the right "calibration mixture" is the dual variable of a minimax problem and is different per layer. No inference cost; calibration cost is T GPTQ solves per layer (seconds each for 1-8B layers).
- Variant 2 (if layer-wise is weak): update w per transformer block using per-domain KL at the block output or final logits on a small held-out slice.
- Analysis contribution: which layers tilt toward which domain (e.g., early layers toward Hindi script, late layers toward code/math) is a figure reviewers like.

(d) Why it could win, baselines, metrics.
- Uniform mixtures average away the hardest domain; a minimax tilt should lift the worst domain at small cost to the average, which is exactly where GPTQ is fragile (3-bit, small models).
- Baselines: GPTQ on C4 only; GPTQ on a token-matched uniform mixture; best of 3-4 hand mixtures (the Microsoft protocol); MaCa normalization; GPTAQ with uniform mixture.
- Metrics: per-domain held-out perplexity and worst-domain relative perplexity increase; GSM8K (CoT), MBPP or HumanEval, a Hindi task (Global-MMLU-hi or IndicXNLI, plus Hindi perplexity), a tool-call benchmark (BFCL simple subset), and standard zero-shot (lm-eval). Key test: leave-one-domain-out (does robustness transfer to a domain not in calibration?).

(e) Compute.
- Models: Qwen2.5-1.5B/3B-Instruct, Llama-3.2-3B-Instruct, Qwen3-1.7B/4B; then Llama-3.1-8B or Qwen3-8B on a 24 GB card. W3 g128 and W2 g64 weight-only, W4 as sanity.
- Hessians: 5 domains x 32 sequences x 2048 tokens; 3B forward passes on a T4 in roughly 10-20 min. T=5 GPTQ solves per layer for a 3B model: roughly 30-60 min on a T4, under 15 min on a 4090 (estimate, not measured).
- Evaluation dominates: save the fake-quantized model in fp16 and run vLLM/lm-eval; ~1-2 h per model per method on a T4 for subsets. One model x 4 methods fits an 8-9 h run on a 4090.
- Note T4/P100 have no bf16; run in fp16 and watch for overflow on Qwen models.

(f) Scoop risk: medium. The Microsoft data-centric PTQ group and the DRQ/SARQC group (Zhuo Sun as corresponding author) are one step away; the multilingual calibration authors list dynamic selection as future work.

(g) Venue: ENLSP or ES-FoMo workshop first (fast, cheap feedback). With 3+ model families, leave-one-domain-out wins and the layer-tilt analysis: TMLR, or EMNLP/ACL Findings for the multilingual angle; ICLR main only if the dual-variable framing comes with a bound and gains at 2-3 bits are large.

### C2. Making adaptive NVFP4 block scales work inside GPTQ ("4/6 that GPTQ does not break")

(a) Gap: Four Over Six ([2512.02010](https://arxiv.org/html/2512.02010v3)) improves NVFP4 with RTN/AWQ/SmoothQuant, but with GPTQ it widens the gap to BF16 by 34.6% on average; its authors say GPTQ's optimization needs changing and leave it as future work. ScaleSweep ([2606.07618](https://arxiv.org/pdf/2606.07618)) fixes scales before GPTQ; SOAR ([2605.12245](https://arxiv.org/pdf/2605.12245)) gets only +0.23 average with GPTQ on Llama-3.1-8B.

(b) Closest: 4/6 (per-block MSE choice, outside GPTQ); ScaleSweep (candidate sweep, pre-GPTQ, diagonal-weighted MSE); SOAR (calibration-free closed form); MR-GPTQ (MSE scale grids, block rotations); NVIDIA ModelOpt "local-Hessian weight scales" (page found in search, could not be opened, so its exact method is unknown: treat as a scoop risk).

(c) Method: at the moment GPTQ reaches each 16-column NVFP4 block, for each row evaluate every scale candidate (max 6, max 4, plus ScaleSweep's few FP8 neighbours) by running the 16-column inner GPTQ update with that scale and measuring the exact incremental GPTQ loss sum_j err_j^2 / d_j^2 (d from the Cholesky factor of H^-1), on the already error-compensated weights; keep the cheapest. Cost about 2-3x the inner loop. Extension: the same "scale choice inside error feedback" for MXFP4 (floor vs ceil exponent per block, a Hessian-aware Midmax).

(d) Why it could win: the 4/6 choice is made on the wrong (pre-compensation, unweighted) error; scoring candidates with the loss GPTQ actually minimizes removes the mismatch. Baselines: RTN, RTN+4/6, GPTQ, GPTQ+4/6 (reproduce the failure first), ScaleSweep+GPTQ, MR-GPTQ. Metrics: WikiText-2/C4 perplexity, lm-eval zero-shot, GSM8K; W4A16 and W4A4 fake-quant.

(e) Compute: fake-quant only, no Blackwell needed for accuracy. Llama-3.2-1B/3B, Qwen3-1.7B/4B on a T4 under 1 h per config; Llama-3.1-8B on a 24 GB card.

(f) Scoop risk: medium-high (NVIDIA ModelOpt, ISTA/Red Hat, the 4/6 authors, ScaleSweep and SOAR groups all work here).

(g) Venue: ES-FoMo / ENLSP workshop or MLSys short paper; main-venue only if it generalizes into a unified "scale selection inside error feedback" across NVFP4, MXFP4 and INT.

### C3. Lattice-reduction-inspired column orderings for GPTQ

(a) Gap: GPTQ is Babai without basis reduction ([2507.18553](https://arxiv.org/html/2507.18553v2)); OJBKQ lists missing permutation/act-order as a limitation ([IJCAI](https://www.ijcai.org/proceedings/2026/0264.pdf)); the random-rotation theory paper cannot explain why act-order beats rotation on 27% of layers ([2611.01669](https://arxiv.org/pdf/2611.01669)). The box-constrained ILS literature has dedicated reordering rules (V-BLAST, SQRD, Chang-Han; [Breen and Chang](https://arxiv.org/pdf/1204.1407)).
(b) Closest: Geometry paper (has an order section I could not read in full), OJBKQ, Provable PTQ (supports norm-descending order).
(c) Method: replace act-order with SQRD/V-BLAST-style orderings on the Cholesky factor; cluster output rows and use per-cluster orderings (Chang-Han uses the target vector, which is row-specific); per-layer choose "rotate vs reorder" by the predicted LDL-trace bound.
(d) Baselines: identity, act-order, Hadamard+GPTQ, OJBKQ. Metric: layer loss, then perplexity/zero-shot at W3 per-channel (where ordering matters most) and g128.
(e) Compute: trivial (1-3B models, minutes per run).
(f) Scoop risk: medium-high (Chang's McGill group is the natural owner; the Geometry paper authors).
(g) Venue: workshop or TMLR; gains at g128 may be small, which is the main risk.

### C4. Decision-token-aware PTQ for small agentic models

(a) Gap: 4-bit raises missed tool calls in Qwen3-1.7B from 6.0% to 17.3% ([workshop page](https://neurips.cc/virtual/2026/171153)) and doubles hallucinated tool calls in some cells ([2607.27275](https://arxiv.org/pdf/2607.27275)); fixes so far are inference-time (repair loops). No quantizer-side method found.
(b) Closest: RSQ (attention token weights), QWER (KL token weights for reasoning), GuidedQuant (gradient weights), AYOT (self-generated calibration). None targets tool-call decision tokens.
(c) Method: calibrate on agent traces; upweight decision tokens (call-or-answer, tool name, argument keys) in the Hessian, weights from full-precision logit margin at those positions.
(d) Baselines: GPTQ/AWQ on C4 and on agent traces, RSQ. Metrics: BFCL, missed-call rate, tau-bench-style per-channel error rates.
(e) Compute: Qwen3-1.7B/4B on a T4; agent evals are the slow part.
(f) Scoop risk: medium (many 2026 workshop papers in this exact setting; the method is a natural next step).
(g) Venue: NeurIPS SLM-Agents-style workshop or ENLSP. Could also be folded into C1 as one of the domains.

---

## 3. Recommendation and first experiments

Best pick: C1 (minimax per-layer domain weights). It attacks a documented, repeated weakness of GPTQ (calibration-domain fragility), the closest prior work stops at hand-picked mixtures, it has a clean story (the calibration mixture is a dual variable), and it ties into Hindi/Hinglish and tool-use domains the user already cares about. Runner-up: C2, the cheapest way to a crisp "we fixed a stated failure" result, but with higher scoop risk and a smaller ceiling.

First experiment for C1 (one day on a 4090, about two on a free T4):
- Model: Qwen2.5-3B-Instruct (second: Llama-3.2-3B-Instruct).
- Setting: W3, group 128, asymmetric, weight-only GPTQ with act-order. Use a small own GPTQ loop (the reference loop is short) or fork `gptqmodel` (current per the llm-compression skill's facts file, 7.15.0 on 2026-12-16); avoid `auto-gptq` (last release 2024-03-01).
- Calibration: 5 domains x 32 x 2048 tokens (C4 English, GSM8K-train CoT, code, Hindi Wikipedia, tool-call traces from a public function-calling set); token budget identical across methods.
- Arms: (1) C4-only; (2) uniform mixture; (3) best of 3 hand mixtures; (4) minimax weights, T=5, eta in {1, 5}.
- Metrics: held-out perplexity per domain and worst-domain relative increase; GSM8K (500), MBPP (500), Hindi perplexity + Global-MMLU-hi subset, BFCL simple; lm-eval zero-shot average.
- Kill criterion (pre-registered): if arm 4 does not improve the worst-domain metric by at least 2 points (downstream) or 5% relative (perplexity) over arm 2 at equal average, and the per-layer weights stay near uniform, stop: uniform mixing is already near-minimax for this setup (still a short negative-result note). If it passes, add leave-one-domain-out, W2, and an 8B model.
- Expected runtime: Hessians ~15 min, quantization ~15-60 min per arm, evaluation ~1-2 h per arm on a 4090.

First experiment for C2 (an afternoon): Llama-3.2-1B and Qwen3-1.7B, NVFP4 W4A16 fake-quant; reproduce GPTQ+4/6 being worse than GPTQ on WikiText-2/C4; then add in-loop Hessian-scored scale choice. Kill if it does not beat both plain GPTQ and ScaleSweep-style pre-GPTQ scales on perplexity in both models.

Practical lesson from the channel notes applies: plan the concrete experiment early and keep review time bounded; both picks have a one-day kill test.

---

## 4. Ideas killed and why

| Idea | Killed by |
|---|---|
| Fix GPTQ error accumulation across layers | GPTAQ (2504.02692), QEP (2504.09629), CAE (2604.07955), Qronos (2505.11695), G2PTQ (2609.31009) |
| Better rounding search (randomized Babai, beam, K-best) | OJBKQ (2602.08376), K-SNRQ (2602.05902) |
| Token-importance or KL-weighted Hessians for reasoning | RSQ (2503.01820), QWER (2612.01177), GuidedQuant (2505.07004), LAQuant (NeurIPS 2026) |
| Self-generated / reasoning-trace calibration | FAQ (2601.11200), AYOT (2608.01078), RECAP (2610.15259), 2504.04823 |
| Fix 3-bit reasoning "overthinking / commitment" failures | Meta logit penalty (2606.00206), failure-mode paper (2606.02011), ReSET (2606.13233), QWER |
| Matryoshka / nested PTQ and self-speculative low-bit drafts | MatGPTQ (2602.03537), BitNest (2610.02800), OPQSpec (2612.16478) |
| Per-layer choice of rotation vs affine transform | Adaptive Layer-Wise Transforms (2511.17809); AMD study (2611.32873) |
| NVFP4 scale search in isolation | 4/6 (2512.02010), ScaleSweep (2606.07618), SOAR (2605.12245), MR-GPTQ (2509.23202) |
| Multi-length calibration | MaCa (2602.07465) |
| Language-targeted calibration mixtures | 2601.18306; AACL Findings 2026 |
| Water-filling / rate-distortion layer quantizers | WaterSIC (ICML 2026), 2611.01669 |
| Mixed-precision bit allocation | ScaleBITS (2602.17698), NSDS (2603.17354), TASA (2607.00908), KRONQ (2607.07964) |
| Robustness to calibration via a perturbation ball | DRQ (2610.11226) |
| Hybrid / recurrent (Mamba, Gated DeltaNet) PTQ | Several 2026 papers seen in search results (e.g., arXiv 2611.01864, 2609.04098, 2609.30950); not opened, but enough titles to call it crowded |
| New 2-bit VQ/trellis codebooks | QTIP, LLVQ (2603.11021), Proteus, GSQ (2604.18556): compute-heavy race with strong groups |
| RoPE-aware weight quantization | Q-ROAR (2509.14391) and 2510.00028 in search results (not opened) |

---

## 5. Limits of this scan
- One screener; web search only (no API-based scholarly search); some long pages read only to ~100k characters; several pages (NVIDIA ModelOpt local-Hessian note, Geometry paper Section 4.5) could not be read.
- Dates of some 2026 arXiv items are inferred from references, as noted by the fetch summaries.
- Runtime numbers are estimates, not measurements.

## 6. Research skills used
- literature-review: search-boundary statement, "cite only what was opened" discipline, marking unopened items, limits section.
- research-ideation: diverge-then-converge; scored the 4 candidates with `scripts/scientific-brainstorming/evaluate_matrix.py` (weights disclosed above; ranks 1-2 swap under ±10% weight change).
- hypothesis-generation: framed each candidate as a falsifiable claim with a pre-stated kill criterion and rival explanations (e.g., "uniform mixture already near-minimax").
- novelty-prior-art-check: decomposed ideas (problem / method / data / claim), ran targeted prior-art queries per idea, named the closest works and what they do not do, used "not found in the logged search" wording. Its API scripts were not run (APIs blocked), so verdicts are lower confidence than the skill's gate requires.
- llm-compression: package facts (gptqmodel current, auto-gptq stale, llmcompressor 0.16.0) and the before/after evaluation gate for the first experiments.
