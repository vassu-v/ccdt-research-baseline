---
name: quant-eval-gate
description: Quantize a model (RTN, GPTQ, AWQ, HQQ, NVFP4/MXFP4 fake-quant) and prove quality with a before/after evaluation gate. Use for any quantization run in this repo. For searching over many recipes with NVIDIA ModelOpt use nvidia-modelopt-quant-recipe-search; for VRAM fit use hf-mem.
license: MIT
---
# Quantization with an evaluation gate

<!-- Stripped from KalarisLabs/research-agent-skills (MIT, see _licenses/KalarisLabs-LICENSE-for-stripped-skills); rewritten to the core steps for ML-systems research. -->

## Steps
1. **Baseline first**: evaluate the unquantized model with the exact prompts, decoding settings and seeds you will use later. Save the numbers.
2. **Quantize into a new folder**, never over the original. Record method, bits, group size, symmetric/asymmetric, calibration data (source, number of sequences x length).
3. **Re-run the identical evaluation.** Report: metric before, after, delta, peak GPU memory (torch.cuda.max_memory_allocated), size on disk.
4. **Research runs use fake-quant** (quantize then dequantize to fp16) so any GPU works; kernels only matter for speed claims.

## Tooling facts (checked 2026-12-22, recheck on PyPI)
- Use gptqmodel (maintained) or a short pure-PyTorch GPTQ; auto-gptq has had no release since 2024-03-01.
- autoawq last released 2025-05-11; prefer llmcompressor or your own AWQ for new work.
- T4/P100 have no bf16: run fp16 and watch for overflow on Qwen models.

## Rules
- Never quote a paper's speedup or accuracy as measured. Label it.
- Quantized models can keep perplexity and still fail long reasoning: always include a generation benchmark (MATH-500, GSM8K) with termination and loop rates.
