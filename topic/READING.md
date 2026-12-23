# Reading list (topic A)
Status: opened = page read by an agent; to-read = found, not yet opened.

| Paper | Why it matters | Status |
| --- | --- | --- |
| [RL fine-tunes small subnetworks (2505.11711)](https://arxiv.org/html/2505.11711) | RL deltas are sparse and small | opened (scout) |
| [Quantization undoes unlearning (2410.16454)](https://arxiv.org/html/2410.16454v2) | Same mechanism in another setting | opened (scout) |
| [Beyond the 80/20 rule: high-entropy fork tokens (2506.01939)](https://arxiv.org/abs/2506.01939) | RLVR acts on fork tokens | opened (scout) |
| [Quantization damage at fork tokens (2606.00206)](https://arxiv.org/html/2606.00206v1) | PTQ damage concentrates at high-entropy tokens | opened (scout) |
| [QuantLRM (2602.02581)](https://arxiv.org/pdf/2602.02581v1) | Uses fine-tuning delta as AWQ importance | opened (scout; re-opened html by topic-A lead) |
| [DAQ (2603.22324)](https://arxiv.org/html/2603.22324) | Delta-aware FP8 scale search; INT4/math future work | opened (orchestrator) |
| [AAQ (2511.07842)](https://arxiv.org/html/2511.07842v3) | Parent-contrastive PTQ loss for safety | opened (scout) |
| [Impact of quantization on LRM RL (2511.15694)](https://arxiv.org/pdf/2511.15694) | PTQ vs QAT for RL; reward only, no reversion analysis | opened (orchestrator) |
| [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/html/2504.04823v2) | Baseline empirical study of quantized reasoners | opened (scout) |
| [RECAP (2610.15259)](https://arxiv.org/pdf/2610.15259) | Reasoning-trace calibration | opened (scout) |
| [Quantization Meets Reasoning (2505.11574)](https://arxiv.org/pdf/2505.11574) | W4 math degradation taxonomy + DPO restore; no delta analysis | opened (topic-A lead, 2026-12-23) |
| [Quantization Inflates Reasoning (EMNLP 2026, 2606.25519)](https://aclanthology.org/2026.emnlp-main.2059.pdf) | CoT token inflation at INT3/INT4; no RL-vs-base | opened (topic-A lead, 2026-12-23) |
| [QWER (2612.01177)](https://arxiv.org/pdf/2612.01177) | (v2 is a different study, see FINDINGS correction 2026-12-23) KL-weighted GPTQ Hessian on reasoning traces: closest prior art to PAQ step 1 | opened (topic-A lead, 2026-12-23) |
| [Safety & skill of LRMs under compute constraints (2509.18382)](https://arxiv.org/html/2509.18382v1) | Quantizes L1 (GPTQ INT4/8); no parent comparison | opened (topic-A lead, 2026-12-23) |
| [QAD for NVFP4 (2601.20088)](https://arxiv.org/html/2601.20088v1) | QAT can break RL capabilities; QAD from BF16 teacher recovers | opened (topic-A lead, 2026-12-23) |
| [QeRL (2510.11696)](https://arxiv.org/html/2510.11696v1) | Quantization noise raises entropy: confound for reversion | opened (topic-A lead, 2026-12-23) |
| [BitDelta (2402.10193)](https://arxiv.org/html/2402.10193) | 1-bit delta compression | opened (topic-A lead, 2026-12-23) |
| [Delta-CoMe (2406.08903)](https://arxiv.org/html/2406.08903v3) | Mixed-precision delta compression | opened (topic-A lead, 2026-12-23) |
| [DeltaZip (2312.05215)](https://arxiv.org/html/2312.05215v3) | Delta compression for serving | opened (topic-A lead, 2026-12-23) |
| [RSQ (2503.01820)](https://arxiv.org/html/2503.01820v1) | Token-importance-weighted GPTQ Hessian | opened (topic-A lead, 2026-12-23) |
| [YAQA (2505.22988)](https://arxiv.org/html/2505.22988v3) | Full-model-KL Hessian rounding; strong baseline idea | opened (topic-A lead, 2026-12-23) |
| [G2PTQ (2609.31009)](https://arxiv.org/html/2609.31009v1) | Gradient + Hessian compensation, KL-to-FP block loss | opened (topic-A lead, 2026-12-23) |
| [Quantization-robust unlearning via LoRA (2602.13151)](https://arxiv.org/html/2602.13151v1) | Quantization masking of small updates | opened (topic-A lead, 2026-12-23) |
| [Quantization Undoes Alignment: bias (2605.15208)](https://arxiv.org/pdf/2605.15208) | Bias emerges at 3-bit; no base model tested | opened (topic-A lead, 2026-12-23) |
| [Audit at the Precision You Deploy (2611.00665)](https://arxiv.org/pdf/2611.00665) | Delta >99% kept at 4-bit yet behavior shifts: key counter-evidence | opened (topic-A lead, 2026-12-23) |
| [Quantization methods and safety (2502.15799)](https://arxiv.org/pdf/2502.15799) | Safety across AWQ/QUIK/AQLM/QUIP# | opened (topic-A lead, 2026-12-23) |
| [Q-realign (2601.08089)](https://arxiv.org/html/2601.08089v1) | PTQ used to restore safety | opened (topic-A lead, 2026-12-23) |
| [Exploiting LLM Quantization (2405.18137)](https://arxiv.org/pdf/2405.18137) | Quantization-conditioned behavior via interval constraints | opened (topic-A lead, 2026-12-23) |
| [RL fine-tunes a sparse subnetwork (2507.17107)](https://arxiv.org/html/2507.17107v1) | RL update sparsity, full rank | opened (topic-A lead, 2026-12-23) |
| [The Path Not Taken (2511.08567)](https://www.arxiv.org/pdf/2511.08567) | RLVR avoids principal weights, prefers small weights | opened (topic-A lead, 2026-12-23) |
| [RL's Razor (2509.04259)](https://arxiv.org/abs/2509.04259) | RL stays KL-close to base | opened (topic-A lead, 2026-12-23) |
| [What RL Brings to Reasoning (2610.24663)](https://arxiv.org/pdf/2610.24663) | ~4% disagreement tokens carry ~90% of RL gain | opened (topic-A lead, 2026-12-23) |
| [Separating base-model and RL contributions (2612.00364)](https://arxiv.org/html/2612.00364) | Random matched-size weight changes as control | opened (topic-A lead, 2026-12-23) |
| [L1 / LCPO (2503.04697)](https://arxiv.org/html/2503.04697v2) | Length RL; parent is DeepScaleR-1.5B-Preview | opened (topic-A lead, 2026-12-23) |
