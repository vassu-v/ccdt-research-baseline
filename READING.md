# Foundational reading (shared by both topics)

Every paper below was checked to exist on arXiv / Hugging Face Papers on
2026-12-23. Topic branches keep their own longer lists in `topic/READING.md`.

## Quantization basics

| Paper | One line |
| --- | --- |
| [GPTQ (2210.17323)](https://arxiv.org/abs/2210.17323) | Layer-wise second-order (Hessian) rounding; the baseline almost every PTQ paper extends |
| [AWQ (2306.00978)](https://arxiv.org/abs/2306.00978) | Protect salient channels found from activations; standard 4-bit method |
| [QLoRA (2305.14314)](https://arxiv.org/abs/2305.14314) | NF4 format and fine-tuning on top of 4-bit weights |
| [QuaRot (2404.00456)](https://arxiv.org/abs/2404.00456) | Hadamard rotations remove outliers so W4A4 works |
| [Scaling Laws for Precision (2411.04330)](https://arxiv.org/abs/2411.04330) | How bit width trades off against parameters and data |

## 2-bit and below

| Paper | One line |
| --- | --- |
| [QuIP# (2402.04396)](https://arxiv.org/abs/2402.04396) | Incoherence processing + lattice codebooks; made 2-bit usable |
| [AQLM (2401.06118)](https://arxiv.org/abs/2401.06118) | Additive vector quantization for 2-bit |
| [QTIP (2406.11235)](https://arxiv.org/abs/2406.11235) | Trellis-coded quantization; the 2-bit accuracy bar |
| [ParetoQ (2502.02631)](https://arxiv.org/abs/2502.02631) | QAT across 1-4 bits; a learning transition between 2 and 3 bits |
| [BitNet b1.58 (2402.17764)](https://arxiv.org/abs/2402.17764) | Ternary weights trained from scratch |
| [SpinQuant (2405.16406)](https://arxiv.org/abs/2405.16406) | Learned rotations for low-bit PTQ |

## Reasoning models and RL

| Paper | One line |
| --- | --- |
| [DeepSeekMath / GRPO (2402.03300)](https://arxiv.org/abs/2402.03300) | The RL algorithm most reasoning models use |
| [DeepSeek-R1 (2501.12948)](https://arxiv.org/abs/2501.12948) | RL for reasoning; source of the R1-Distill models we quantize |
| [RL fine-tunes small subnetworks (2505.11711)](https://arxiv.org/abs/2505.11711) | RL changes few weights by small amounts (key to topic A) |
| [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/abs/2504.04823) | Benchmark of quantized reasoning models (key to both topics) |
