# 2-bit baselines: code, fit, numbers, checkpoints

Checked 2026-12-23 (UTC). Companion to `topic/EXPERIMENTS.md` section 2.
Nothing was run or downloaded as weights. Every T4 verdict below is a
judgement from code, READMEs and file sizes, not a test.

How sources are marked:
- **[paper]** paper text read on the Hugging Face mirror (`hf://papers/<id>`). Some mirrors were read only in part.
- **[README]** repo README or LICENSE opened on raw.githubusercontent.com.
- **[card]** Hugging Face model repo page or files.
- **[landscape]** second-hand from `topic/survey/landscape.md`, not re-opened here.
- **not opened** named only, not verified.

## 0. Read this first

1. **W2 Qwen3 checkpoints already exist** for two baselines (OnQ, ReasoningQAT) at 1.7B, 4B and 8B. E2 can evaluate them under our own protocol with no recovery cost. Nothing comparable was found for R1-Distill-Qwen-1.5B, so E1 has to quantize.
2. **ThinkBit figures quoted in the repo do not match the HF mirror of 2610.34886.** See section 5. Check the PDF before quoting any of them.
3. **Published 2-bit reasoning numbers** were found for RTN, GPTQ, AWQ, AutoRound, EfficientQAT, BitDistiller, ReasoningQAT, OnQ and ThinkBit. None were found for GPTAQ, HIGGS, QTIP, YAQA, VPTQ, HARP, or GSQ on small models.

## 1. Code, license, Qwen support

| Baseline | Official code | License | Qwen2 / Qwen3 | Source |
| --- | --- | --- | --- | --- |
| GPTQ | [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) | Apache-2.0 | No in official repo (OPT, BLOOM, Llama scripts; old transformers). Yes through [ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) (Apache-2.0), which lists qwen2 and qwen3 | [README] |
| GPTAQ | [Intelligent-Computing-Lab-Yale/GPTAQ](https://github.com/Intelligent-Computing-Lab-Yale/GPTAQ) | no LICENSE file found | Through GPTQModel (`v2=True`) | [README] |
| EfficientQAT | [OpenGVLab/EfficientQAT](https://github.com/OpenGVLab/EfficientQAT) | MIT | README covers Llama and Mistral-family, no Qwen scripts. The ReasoningQAT repo builds on it and supports Qwen3 | [README] |
| GSQ | [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ) | Apache-2.0 | Qwen3, Qwen3-MoE, Qwen3.5/3.6 wrappers. No Qwen2 wrapper listed | [README] |
| HIGGS | in [transformers](https://github.com/huggingface/transformers) (`HiggsConfig`), kernels in [HanGuo97/flute](https://github.com/HanGuo97/flute) | Apache-2.0 both | Docs example uses Qwen3-8B. FLUTE's listed kernel shapes are LLaMA-3 and Gemma-2 | [README], docs |
| QTIP | [Cornell-RelaxML/qtip](https://github.com/Cornell-RelaxML/qtip) | GPL-3.0 | No. Llama-based scripts, needs a port | [README], source files |
| YAQA | [Cornell-RelaxML/yaqa](https://github.com/Cornell-RelaxML/yaqa) | GPL-3.0 | No Qwen scripts found. Based on QTIP | [README] |
| VPTQ | [microsoft/VPTQ](https://github.com/microsoft/VPTQ) | MIT | Qwen2.5 supported (released 7B and up) | [README] |
| HARP | [brain-lab-research/HARP](https://github.com/brain-lab-research/HARP) | GPL-3.0 (one LICENSE per fork, none at root) | `harp_quip` has Qwen3 scripts (default Qwen3-8B). None found in `harp_qtip`. No Qwen2 found | [README], source files |
| ThinkBit | none found. Paper says code will be released on acceptance | n/a | n/a | [paper] |
| OnQ | [Boyuannz/onq](https://github.com/Boyuannz/onq) | Apache-2.0 | Qwen3 (1.7B, 4B, 8B) | [README] |
| ReasoningQAT | [yasu0001/ReasoningQAT](https://github.com/yasu0001/ReasoningQAT) | no LICENSE file found | Qwen3 | [README] |
| BitDistiller | [DD-DuDa/BitDistiller](https://github.com/DD-DuDa/BitDistiller) | MIT | README examples are LLaMA-2, WizardCoder, MetaMath. No Qwen3 | [README] |

"No LICENSE file found" means several file names returned 404. Treat reuse as not granted until the authors say otherwise.

## 2. T4 fit (16 GB, fp16, 1.5-1.7B) and time

Time figures are quotes from the named source on the named hardware. None is a measurement of ours, and none should be scaled to a T4 without a test.

| Baseline | T4 verdict (judgement, untested) | Time quoted |
| --- | --- | --- |
| GPTQ | Likely fits. Block-wise, small | [paper 2210.17323] OPT-175B / BLOOM-176B in about 4 GPU-h |
| GPTAQ | Likely fits, through GPTQModel | [paper 2504.02692] Table 2, 4-bit with QuaRot, one A100: L3-8B 0.3 h (GPTQ 0.2 h) |
| EfficientQAT | Memory likely fits (block-wise). Time unknown. Official code needs a Qwen port | [paper 2407.11062] Llama-2 7B 4.8 h, 70B 40.9 h, one A100-80GB |
| GSQ | Memory may fit block-wise. The published recipe (4096 sequences x 4096 tokens, 20 epochs) probably will not fit one session. README says tested only on H100; optimizer runs in bf16 or fp32 and T4 has no native bf16; its vLLM eval needs Ampere or Hopper | [paper 2604.18556] Table 9, 8 x H200: Llama-3.1-8B 10 h, 70B 68 h. Section A.4 |
| HIGGS | Quantization itself is data-free and cheap. Running 2-bit through FLUTE on T4 is doubtful: 2-bit kernels need a source build and T4 is not a listed GPU. Our E1 arm A4 is our own implementation, so this does not block E1 | no time found in the part read |
| QTIP | Unlikely within the 2 h kill rule, because of the Qwen port | [landscape, citing 2603.04162] about 12 h on an 11B model, A100 |
| YAQA | Unlikely. Needs the port plus Hessian sketches | [paper 2505.22988] Sketch A about 20 GPU-h, Sketch B about 30 GPU-h, for a 10B model |
| VPTQ | Unknown. Qwen2.5 path exists | [README] about 17 h for a 405B model |
| HARP | Unknown. Qwen3 scripts exist in `harp_quip` | [paper 2605.29843] Table 8, Llama-2-70B on H100: RHT about 6 GPU-h, HARP about 31-80 GPU-h, Hessians excluded |
| ThinkBit | Cannot run, no code | none found in the mirror |
| OnQ | Do not reproduce on T4 (verl + vLLM on H100/H200). Evaluate the released checkpoint | [paper 2610.29378] GPU-hours not reported |
| ReasoningQAT | Do not reproduce on T4 (examples assume 4 GPUs). Evaluate the released checkpoint | [landscape] about 80 H100-h for 1.7B W2 |
| BitDistiller | Unknown. KD-QAT, examples are multi-GPU | [paper 2402.10631] Table 6, WizardCoder-7B on one A100-80G: 3.02 h total (1.47 data, 0.63 init, 0.92 QAT) |

For EXPERIMENTS.md: the "QTIP 2-bit (or YAQA/VPTQ)" row will probably end as "not run". If a vector or lattice representative is wanted, `harp_quip` is the one found with Qwen3 scripts. I did not check whether it can run the plain RHT (QuIP#) arm alone.

## 3. Released 2-bit checkpoints

### 3.1 Directly useful [card]

| Repo | Base | Format | Notes |
| --- | --- | --- | --- |
| `BoyuannnZ/OnQ-Qwen3-{1.7B,4B,8B}-W2` | Qwen3 | materialized fake-quant, BF16, stock transformers | Apache-2.0, uploaded 2026-10-14. 1.7B: `model.safetensors` 3,441,185,608 bytes. W2 g128 uniform asymmetric. W3 also released |
| `kusakana/ReasoningQAT-Qwen3-{1.7B,4B,8B}-2bit` | Qwen3 | "pseudo-quantized" W2 g128, stored FP16 | Apache-2.0 on card, 2026-03-20. 1.7B is the same size as above. Uploader not verified to be the paper authors |

Notes:
- The OnQ README and paper link a `Ryannnnnnz/...` namespace. Its `SHA256SUMS` for 1.7B-W2 is identical to the one under `BoyuannnZ`.
- Both are dense fake-quant files: they give accuracy, not memory or speed.
- Judgement: on a T4 the BF16 OnQ file has to be loaded as fp16 or fp32. 1.7B in fp32 is about 6.9 GB and fits, and avoids fp16 activation overflow. Check that the BF16 teacher and each checkpoint are loaded in the same dtype.
- The OnQ README inference example uses temperature 0.6, top-p 0.95, top-k 20. The paper's evaluation uses top-p 1.0.

### 3.2 Other 2-bit releases

| Repo | What it is |
| --- | --- |
| `ISTA-DASLab/Qwen3-4B-GGUF-GSQ`, `Qwen3-8B-GGUF-GSQ` | llama.cpp Q2_K refined with GSQ (4B card opened). Not the plain INT2 g128 format. No 1.7B or 1.5B |
| `fifrio/Qwen3-1.7B-{gptq,slimllm,tacq}-2bit-calibration-*` | language-calibration variants. not opened |
| `irish-quant/Qwen-Qwen3-1.7B-2bit`, `irish-quant/deepseek-ai-DeepSeek-R1-Distill-Qwen-1.5B-2bit` | no README, method unknown |
| `umgbhalla/mlx-...` R1-Distill-Qwen-1.5B 2-bit | MLX only |
| `Genrius-AI/Qwen3-1.7B-Pingala8-2bit` | llama.cpp trellis GGUF |
| `VPTQ-community` | Qwen2.5-Instruct 2-bit at 7B, 14B, 32B, 72B |
| `kaitchup/Qwen2.5-1.5B-Instruct-gptqmodel-2bit` | empty card |
| relaxml (QTIP), brain-lab (HARP), ChenMnZ (EfficientQAT) | no Qwen among the 2-bit releases seen (Llama-family and similar) |
| `galqiwi/Qwen3-1.7B-HIGGS-4bit`, `Hschen335/Qwen3-1.7b-QTIP-4Bit` | 4-bit only, third party |
| `TheS3b/Qwen3-EfficientQAT-w2g64` | third party, not opened |
| `BitDistiller/Qwen-8B-w2g64-*` | first-generation Qwen. not opened |

No ThinkBit checkpoint was found by Hugging Face search. A search not finding a repo does not prove none exists.

## 4. Published 2-bit reasoning numbers

Numbers from different rows of this section use different protocols. Do not put them in one column.

### 4.1 OnQ, 2610.29378 [paper]

Format: W2 g128 uniform asymmetric, BF16 activations, linear layers of transformer blocks.
Protocol: thinking mode, EvalScope 1.5.1, temperature 0.6, top-p 1.0, top-k 20, one response per question, cap 32,768 tokens (8,192 for selected PTQ rows), seeds 42/43/44 (AutoRound seed 42 only). AIME 2024-2026, 90 problems.

Table 1, GSM8K / MATH-500 / AIME24-26:

| Method | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
| --- | --- | --- | --- |
| BF16 | 90.55 / 90.13 / 41.85 | 94.59 / 94.93 / 70.37 | 95.73 / 95.53 / 71.85 |
| GPTQ | 1.92 / 2.53 / 0.00 | 1.74 / 2.13 / 0.37 | 1.26 / 1.53 / 0.00 |
| AutoRound | 11.30 / 4.80 / 0.00 | 32.83 / 15.40 / 0.00 | 60.88 / 34.00 / 0.00 |
| EfficientQAT | 46.70 / 36.20 / 0.37 | 85.90 / 74.93 / 11.85 | 81.00 / 75.00 / 11.48 |
| BitDistiller | 46.63 / 30.33 / 0.00 | 82.76 / 70.60 / 10.37 | 90.60 / 79.00 / 22.59 |
| ReasoningQAT | 71.44 / 60.60 / 4.81 | 86.25 / 77.60 / 18.89 | 90.52 / 85.27 / 28.15 |
| OnQ | 79.05 / 69.33 / 10.37 | 91.15 / 87.07 / 34.81 | 93.48 / 90.60 / 44.07 |

Table 2 (W2, GSM8K / MATH-500 / AIME), 1.7B stages: RTN 1.67 / 2.40 / 0.00; plus calibration 42.84 / 25.60 / 0.00; OnQ 79.05 / 69.33 / 10.37.
Table 7 (truncation, 1.7B MATH-500 / AIME, %): EfficientQAT 32.53 / 81.85, BitDistiller 39.87 / 73.70, ReasoningQAT 8.33 / 28.52, OnQ 2.20 / 14.81.
Table 9 (seed SD, 1.7B MATH-500): EfficientQAT 2.75, BitDistiller 3.48, ReasoningQAT 1.39, OnQ 0.31.

Caveats for our use:
- OnQ's GPTQ baseline has **activation ordering disabled** (damping 0.01, asymmetric, block 128; Appendix A.5). Our GPTQ uses act-order, so it is a different and possibly stronger baseline.
- Its EfficientQAT and ReasoningQAT rows start from OnQ's own Block-AP checkpoint, not from those methods' native pipelines.

### 4.2 QAT study, 2601.14888 [paper]

Protocol: LightEval + vLLM, temperature 0.6, top-p 0.95, cap 32,768, mean of three seeds. AIME-120 (2022-2025). W2 g128, linear layers except embedding and lm_head. Its "Reasoning-QAT" is this study's workflow, **not** the ICLR 2026 ReasoningQAT method.

Table 3, AIME-120 / MATH-500 / GSM8K:

| Model | BF16 | GPTQ W2 | AWQ W2 | Reasoning-QAT W2 |
| --- | --- | --- | --- | --- |
| R1-Distill-Qwen-1.5B | 21.67 / 84.40 / 84.61 | 0.00 / 3.67 / 2.86 | 0.00 / 0.00 / 0.00 | 5.15 / 55.00 / 55.02 |
| Qwen3-0.6B | 11.11 / 74.00 / 79.00 | 0.00 / 0.60 / 0.13 | 0.00 / 0.00 / 0.00 | 0.56 / 20.20 / 30.33 |
| Qwen3-4B | 58.89 / 95.33 / 94.49 | 0.00 / 4.80 / 5.28 | 0.00 / 0.00 / 0.00 | 22.78 / 78.27 / 82.96 |

Its EfficientQAT and BitDistiller comparison (Table 4) is at W3 only. No per-method GPU-hours were found in the sections read.

### 4.3 ThinkBit, 2610.34886 [paper]

Format: scalar, symmetric, one BF16 scale per 128, mixed ternary/2/3-bit at 2.0 decoder bits per weight. So it is not a uniform W2 baseline.
Protocol: lm-eval + vLLM on dense BF16 exports. "Sampled MATH-500" = 4 samples, temperature 0.6, top-p 0.95, top-k 20, up to 32k new tokens, counted only if `</think>` closes. AIME@16 = mean pass@1 over 16 samples.
Table bodies are missing from the mirror, so these come from the running text.

| Sampled MATH-500 | 1.7B | 8B | 14B |
| --- | --- | --- | --- |
| BF16 | 91.2 | 96.9 | 97.5 |
| ThinkBit selected (Table 6) | 73.0 | 92.2 | 94.8 |
| EfficientQAT on their data (Tables 6/7) | 34.2 | 71.9 | 85.4 |
| BitDistiller on their data | 27.8 | 66.4 | 84.9 |
| Unsloth Q2_K | 41.9 | 91.1 | 95.0 |

AIME@16, ThinkBit vs BF16: 12.3 vs 41.4 (1.7B), 46.9 vs 71.2 (8B), 57.7 vs 73.6 (14B).
Ablations at 1.7B (Tables 4, 8, 9): tuned GPTQ start 18.5 after recalibration and 32.6 after QAT; ThinkBit 47.5 and 43.0.

### 4.4 Others

- **ReasoningQAT (ICLR 2026)**: PDF not opened; `proceedings.iclr.cc` is outside this session's network allowlist. [landscape] gives Qwen3-8B W2 MATH-500 about 80.4 vs 94.0 full precision, LiveCodeBench 28.5 vs 73.0. Verify before quoting.
- **GSQ**: reasoning results only for Kimi-K2.5, Table 3 (AIME25 93.00 vs 95.33 base, MATH-500 97.32 vs 96.68, temperature 1.0, top-p 0.95, 10 and 5 repetitions, 2.125 bits per parameter). Not comparable to our models. Its README reports Llama-3.1-8B zero-shot averages (FP16 73.71, GPTQ 37.53, EfficientQAT 63.79, GSQ 68.55, QTIP 69.88).
- **GPTAQ, HIGGS, QTIP, HARP**: perplexity and zero-shot tasks only in the parts read.
- **YAQA, VPTQ**: none found. The VPTQ mirror holds only the introduction.
- **BitDistiller (own paper)**: LLaMA-2-era models and tasks, no long-reasoning benchmarks.

## 5. Mismatches with existing repo files

The full HF mirror text of 2610.34886 (about 132k characters, submitted 2026-10-26) was searched. Table bodies are absent from it, so a number that appears only inside a table would not be seen.

| In the repo | Where | Mirror says |
| --- | --- | --- |
| ThinkBit 1.7B MATH-500 79.5 | EXPERIMENTS.md reference points; landscape.md | 73.0 |
| ThinkBit 1.7B AIME 18.0 | landscape.md | 12.3 |
| ThinkBit 8B 93.8 MATH / 51.0 AIME | landscape.md | 92.2 / 46.9 |
| ThinkBit 31.6 GPU-h (also 280) | EXPERIMENTS.md; landscape.md | no GPU-hour figure found |
| Recalibration only 46.6 vs 79.5 after QAT | landscape.md gap (5) | 46.7 (Rec-h2) vs 73.0 |
| "GPTQ start 35.0" vs full 43.0 | EXPERIMENTS.md section 1 | 35.0 is the layer-wise-start (no codeword search) ablation. Tuned GPTQ start is 32.6 |

Possible cause: landscape.md may have read a different version. I could not check, since arXiv is blocked.

## 6. Papers 2612.24291, 2612.12635, 2612.33476

All three return "no such paper" on Hugging Face papers as of 2026-12-23 (`metadata.json` lookup), and searches by short name found no match. This says nothing about whether they are on arXiv.
