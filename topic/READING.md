# Reading list (topic B)

Status key: opened = page read with WebFetch on 2026-12-23 by the topic-B lead (claims in our files come from that page); opened (scout) = read by the Dec 23 scout, not re-opened; not opened = title/snippet only or rate-limited.

| Paper | Why it matters | Status |
| --- | --- | --- |
| [OnQ (2610.29378)](https://arxiv.org/html/2610.29378) | Best 2-bit reasoning numbers (Qwen3-8B AIME 44.07 vs 71.85); on-policy distillation; closest prior work | opened (Table 1 read) |
| [ThinkBit (2610.34886)](https://arxiv.org/pdf/2610.34886) | Strictly scalar 2.0-bpw mixed tiers; 8B AIME@16 46.9 vs 71.2; no rotation; on-policy named as future work | opened |
| [Beyond 4 Bits (2610.28537)](https://arxiv.org/html/2610.28537v1) | Scalar rotation PTQ chance-level at 2 bits; VQ + short recovery | opened |
| [Reasoning-QAT study (2601.14888)](https://arxiv.org/pdf/2601.14888) | W2 tables for R1-1.5B / Qwen3; GPTQ init helps QAT | opened |
| [ReasoningQAT, ICLR 2026 (Okoshi et al.)](https://proceedings.iclr.cc/paper_files/paper/2026/file/209423f076b6479ab3a4f45886e30306-Paper-Conference.pdf) | W2 reasoning QAT, ~80 H100-h for 1.7B | opened |
| [Train Where the Quantized Model Goes (2609.26708)](https://arxiv.org/html/2609.26708) | OPD after QAD; bad init gives no useful rollouts; GPU-h reported | opened |
| [OnlineQAT (2610.09346)](https://arxiv.org/html/2610.09346v1) | W2 OPD on Qwen3-1.7B, small gain | opened |
| [Extreme low-bit failure modes (2606.02011)](https://arxiv.org/html/2606.02011v1) | Loop/commitment failures at W2; QuIP# untested | opened |
| [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/html/2504.04823v2) | W3/W4 reasoning baselines, R1-distill family | opened |
| [Meta overthinking (2606.00206)](https://arxiv.org/pdf/2606.00206) | Hesitation tokens at high-entropy positions | opened |
| [RTAQ (2611.37751)](https://arxiv.org/pdf/2611.37751) | Termination-aware 3-bit pinning (MoE only) | opened |
| [Token inflation, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2059.pdf) | INT3 token inflation | opened |
| [QuantLRM (2602.02581)](https://arxiv.org/html/2602.02581v1) | Fine-tuning deltas as importance (W3) | opened |
| [Quantization Meets Reasoning (2505.11574)](https://arxiv.org/html/2505.11574v3) | 4-bit DPO restoration | opened |
| [BitCal-TTS (2605.05561)](https://arxiv.org/pdf/2605.05561) | NF4 decoding control | opened |
| [GSQ (2604.18556)](https://arxiv.org/html/2604.18556) | Best simple scalar 2-bit PTQ; trails QTIP by ~1.3-1.7 pts | opened |
| [QTIP (2406.11235)](https://arxiv.org/abs/2406.11235v4) | Trellis 2-bit accuracy bar | opened (abstract) |
| [QuIP# (2402.04396)](https://arxiv.org/html/2402.04396v2) | RHT + E8P; Hadamard incoherence | opened (first ~100k chars) |
| [AQLM (2401.06118)](https://arxiv.org/abs/2401.06118) | Additive VQ | opened (abstract) |
| [PV-Tuning (2405.14852)](https://huggingface.co/papers/2405.14852) | VQ fine-tuning | opened (HF page) |
| [YAQA (2505.22988)](https://arxiv.org/abs/2505.22988) | End-to-end adaptive rounding | opened (abstract) |
| [HIGGS (2411.17525)](https://arxiv.org/abs/2411.17525) | Hadamard + MSE-optimal grids (prior art for non-uniform scalar under rotation) | opened |
| [Q-Palette (2509.20214)](https://arxiv.org/abs/2509.20214v2) | Fractional-bit quantizers after rotation | opened (abstract) |
| [SAGE (2610.14745)](https://arxiv.org/html/2610.14745) | 2.25-bpw VQ with reasoning evals | opened |
| [HARP (2605.29843)](https://arxiv.org/html/2605.29843) | Learned RHT refinement; RHT 2-bit decode speed numbers | opened |
| [ButterflyQuant (2509.09679)](https://arxiv.org/html/2509.09679v3) | Learnable rotations W2A16 | opened |
| [Spectral rotations (2605.25203)](https://arxiv.org/html/2605.25203) | WHT + AutoRound W2 on small Qwen2.5 (ppl still ~50) | opened |
| [PolarQuant (2603.29078)](https://arxiv.org/html/2603.29078v1) | WHT + Lloyd-Max levels | opened |
| [Bielik-Q2-Sharp (2603.04162)](https://arxiv.org/pdf/2603.04162) | 2-bit methods compared on 11B; calibration hours; rotation scalar loops | opened |
| [R2Q (2511.21736)](https://arxiv.org/html/2511.21736) | Residual 1+1-bit QAT | opened |
| [EfficientQAT (2407.11062)](https://arxiv.org/abs/2407.11062) | Block-AP init; scale-only E2E-QP | opened (abstract) |
| [ParetoQ (2502.02631)](https://arxiv.org/html/2502.02631v2) | 2-bit QAT "reconstruction" regime | opened (first ~100k chars) |
| [UPQ (2506.09104)](https://pith.science/paper/2506.09104) | INT4 -> INT2 progressive distill-QAT | opened (Pith summary) |
| [Recover-LoRA (2606.04238)](https://arxiv.org/html/2606.04238v1) | LoRA KD at INT2; math recovers worst | opened |
| [QuEST](https://lacuna.tiptreesystems.com/work/quest-training-accurate-llms-over-highly-compressed-weights-and-activation/wrk_53af2398995f61deb7e4f1201edc39e2) | Hadamard inside QAT (from scratch) | opened (index page) |
| [QWER (2612.01177)](https://arxiv.org/abs/2612.01177) | KL-weighted Hessians for reasoning | opened (scout) |
| RECAP 2610.15259, FAQ 2601.11200, RSQ 2503.01820, AYOT 2608.01078, GuidedQuant 2505.07004, KRONQ 2607.07964, GPTAQ 2504.02692 | reasoning calibration / Hessian weighting / GPTQ variants | opened (scout) |
| ConciseQuant 2612.24291; "Quantized Models That Think Too Long" 2612.12635; FisherQuant 2612.33476 | December 2026 reasoning-PTQ papers; possible overlap | not opened (fetch rate-limited twice): re-check before E2 |
| SignRot 2611.16502; block rotations 2601.22347, 2505.03810; CurveTQ 2610.09212 | rotation design | not opened (titles only) |
