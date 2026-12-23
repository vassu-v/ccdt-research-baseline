# The two closest papers: what they measured on stored parameters

2026-12-23. Question: which stored parameters (codes, group scales, norm gains) carry 2-bit reasoning recovery?
Both papers were first read on the Hugging Face paper mirror, where most table bodies are missing. **Update, same
day:** the PDFs were then read from export.arxiv.org (v2 of both, plus v1 of 2610.28537). Two changes:
- ThinkBit Table 8 gives sampled MATH-500 for scale recalibration on Qwen3-1.7B: **gains only 34.0, scales only 48.5,
  both 47.5** (greedy 27.8 / 39.2 / 40.6). Scales vs gains is settled for offline recovery.
- The Beyond 4 Bits scalar scales-only result ("rescaling does not rescue the scalar model") is **in v1 only**; v2
  (2026-11-16) no longer has it, for reasons not stated. Cite it as v1, or not at all.
Other table numbers below that came from the mirror have not all been re-checked against the PDFs.

## 0. Verdict: partly done (confidence medium-low)

- Scales vs norm gains: **done** by ThinkBit (offline distillation, Qwen3-1.7B).
- Scales only vs scales + codes: **partly done** by ThinkBit (offline, stages in sequence, budgets not matched).
- Scales only on a rotated scalar model: **done once, negative** (Beyond 4 Bits, Phi-4-mini, not a reasoning test).
- Swapping codes and scales between a calibrated and a recovered checkpoint, on reasoning: **not found** (open).
- The same question for on-policy recovery: **not found** (open).

## 1. ThinkBit (arXiv 2610.34886, "Search Codewords, Recalibrate Scales, Select by Reasoning")

Setup: scalar ternary/2/3-bit tiers, group 128, no zero point or rotation (§2.1). Stages: codeword search (GSQ),
recalibration of scales + RMSNorm gains with codes frozen (§2.4, forward KL), then QAT that moves codes, scales and
gains (§2.5). Offline distillation only. Qwen3-1.7B, 8B, 14B. MATH-500 is sampled and strict unless noted.

### Measured
| What | Result | Where |
|---|---|---|
| Scales + gains, codes frozen | MATH-500 14.8 to 47.5; perplexity 46.91 to 19.46 (1.7B) | §4, Table 4 |
| Scales alone vs gains alone vs both | held-out KL: start 0.641, scales 0.282, gains 0.418, both 0.282 | §4, App. E and H, Tables 8, 19 |
| How far scales move | median 6%; correlation 0.07 with the least-squares weight fit; weight error rises | §4, App. H, Table 20 |
| Block error vs output error | blocks get less faithful, output KL improves (1.30 to 0.57) | App. H, Table 21 |
| Codes then allowed to move (short QAT) | 6.4% of codes change, almost all one step; MATH-500 47.5 to 43.0 | §4, Table 4, App. J |
| Same, long reasoning data, 500 MATH training problems | codes moving vs frozen: 63.1 vs 45.0 (1.7B), 88.3 vs 86.2 (8B), 92.7 vs 91.9 (14B) | §5 |
| Better codes, scales retrained for each | searched vs layer-wise codes: 47.2 vs 22.8 | §7, Table 9 |
| Tuned GPTQ starts, same recalibration | 18.5 and 24.1 vs 47.5 | §7, Table 9, App. E, Table 14 |
| Skip recalibration, then QAT | MATH-500 37.0 vs 43.0 | §7, Tables 8, 9 |
| Undo QAT code changes in one layer class (MLP or attention) | mixed effects on MMLU, HumanEval, GSM8K | App. E, Table 8 |
| Move codes toward BF16 weights without training | worse than leaving them | App. E, Table 8 |
| Latent start x learning rate | with latents on the codes, almost no code changes | App. I |
| Trace closing vs accuracy on closed traces | search mostly raises accuracy; recalibration and QAT mostly change closing | §4, Tables 5, 23 |
| Forced answer at a token budget | the 0.52 GB checkpoints' lead over GGUF Q2_K is termination | App. K, Table 22 |

### Not measured (as far as the mirrored text shows)
- No on-policy training. It is named as future work (§9).
- No hybrid that takes all scales from one checkpoint and all codes from another. The layer-class "revert" is the
  nearest thing (a partial code swap under the later scales).
- No accuracy for the closed-form least-squares scales (only weight error). Check Table 20.
- No matched-token curve of scales-only vs codes-moving. Tokens are given (805M, 719M, 2.1B); no GPU-hours seen.
- No rotated start. Rotations "could be combined" (§8).
- (Settled from the PDF: Table 8 does give MATH-500 for scales-only and gains-only.)

## 2. Beyond 4 Bits (arXiv 2610.28537, data-centric PTQ and recovery)

Setup: recovery freezes codes or codebook assignments and trains only quantization parameters (§3.2). Main results
are vector codebooks (YAQA, VPTQ, about 2.3 bits). Offline data, greedy decoding, mostly QA, GSM8K, HumanEval.

### Measured
| What | Result | Where |
|---|---|---|
| Scalar scales only (Phi-4-mini, Hadamard + activation-ordered GPTQ, g128, web data) | QA barely leaves the floor; GSM8K and HumanEval near zero; "rescaling does not rescue the scalar model" | App. A.7, §4.6 |
| Codebook only, assignments frozen | helps Phi-4-mini generation; mixed or none on Llama-3.1-8B and Qwen3-30B-A3B | §4.6, Table 8 |
| Recovery budget curve (codebook only) | generation gains 6.3 points by 3,200 examples, then flat | Fig. 5, Table 22 |
| Accuracy vs training compute across methods | cheap vector recovery vs GSQ and BitDistiller (full QAT) | Fig. 1b, 13, 14; Table 4 |
| Calibration x recovery data | best recovery data depends on calibration data | §4.2, Tables 1, 2 |
| Extra parameters (LoRA + codebook) | raises generation but changes the format | App. A.11, Tables 30, 31 |
| Rotations, fixed or learned | scalar 2-bit stays at the floor | §4.3, App. A.3, Table 12 |

### Not measured
- No swaps, no scales vs gains split (norms stay in half precision), no zero-point recovery (stated in A.3).
- No scalar run that lets codes move from the same start under the same recipe. BitDistiller is a different pipeline.
- No long-reasoning test of the scalar scale-only run. The overthinking study (§4.7) is 40 problems on a VQ model.
- No on-policy recovery. No numbers for the A.7 scalar run appear in the mirrored text.

## 3. Brief search for other answers

Hugging Face paper search and a few web searches; not a full sweep. No paper found that does the swap on reasoning.
- OnQ 2610.29378 (opened, with appendix): reports RTN, calibration, on-policy stages (Table 2) and truncation
  (Table 8). Trains latent weights and scales together. No split of which one did the work and no code-change count.
- 2610.22771: frozen-code scale training that moves scale gains between FP and INT3 models. Since read; see section 6.
- SALTQ 2612.24385: trains zero points everywhere and codes in a few columns. Since read; see section 6.

## 4. What would be clearly new

**Experiment 1: swap test on a calibrated and recovered pair** (evaluation only, cheap).
- Hybrids: start codes + recovered scales, and recovered codes + start scales. Qwen3 W2, MATH-500, with trace
  closing and accuracy on closed traces reported separately.
- Add a short scale-only refit on each hybrid. A raw hybrid can fail just because the two sets were trained together;
  the refit separates that from "the information is in the codes".
- Add the closed-form scale refit as a no-training control.
- Do not plan on a gains swap with OnQ: the paper says it trains W and s only. Check the checkpoints' norm weights.
- The released checkpoints named in the E2 plan have an unverified uploader; check them first.

**Experiment 2: matched-token curve, codes frozen vs codes moving, under one on-policy loss** (needs training).
- Same start, prompts and token counts; several budget points; 1.7B, plus 4B if affordable.
- This tests whether ThinkBit's "gap shrinks with model size" holds on-policy and at equal budget.

## 5. What a reviewer will say is already known

1. Recalibrating scales with frozen codes recovers a lot of 2-bit reasoning (ThinkBit §4; PEQA-style tuning).
2. Scales matter and norm gains add little (ThinkBit Tables 8, 19). Do not present this as a finding.
3. At 1.7B, moving codes beats scales only after long reasoning-data training; at 8B and 14B the gap is small (§5).
4. Starting codes matter even after scales are refit (ThinkBit: 47.2 vs 22.8).
5. Only a few percent of codes move, one step each, mostly toward BF16 (ThinkBit §4, App. J).
6. Much of the 2-bit gap is non-termination (ThinkBit App. K, L; OnQ Table 8).
7. Rotated scalar + scales only already failed (Beyond 4 Bits A.7).
8. Accuracy vs training compute has been plotted at 2 bits (Beyond 4 Bits), though not for this split.

**Bottom line:** "which parameters carry recovery" is not new as a headline. The defensible version is narrower:
a controlled swap-and-refit attribution, at matched budget, including an on-policy checkpoint. It is a workshop or
TMLR-sized result, and it is most interesting if the swaps disagree with the sequential-stage reading above.

## 6. Five more papers, read in full (PDFs from export.arxiv.org, 2026-12-23)

**Verdict unchanged: partly done, confidence medium-low.** None of the five swaps codes and scales between a
calibrated and a recovered checkpoint, refits after such a swap, or runs on-policy distillation with codes frozen.
This is a statement about these five, not a new search. Numbers are the authors'; we measured none of them.
Figures were read as extracted text, so values shown only as plot graphics were not checked.

### 6.1 Cross-precision scale gains (arXiv 2610.22771v2). Closest of the five in method

- **Setup:** Qwen3-1.7B and Llama-3.2-3B, asymmetric INT3 g128. Codes and zero points stay frozen; only group
  scales train, offline, on a mix of text loss and teacher KL over multiple-choice options.
- **Measured:** relative gains (new scale / initial scale) learned on FP or INT3, installed on the other with no
  training, keep 76.9%-90.5% of the self-trained drop in text loss (Qwen, 393,216 scales in four MLP down-projections).
  Each side still prefers its own gains. Shuffling groups within a layer destroys the transfer (Table 3). Removing any
  one of the four layers hurts more than shrinking all four equally. Training all 22.02M scales on a small pool at
  learning rate 0.01 overfits (unseen perplexity 2.06x-2.28x); 0.001 does not (Table 5).
- **Our swap-and-refit:** not answered. It moves scales only, between representations of one model. Codes are never
  moved or changed, there is no recovered checkpoint with different codes, no refit after installing, no reasoning test.
- **Our on-policy question:** not addressed.
- **Stated limits (section 7):** two models, INT3 g128 only, fixed calibration objectives, one seed (intervals cover
  evaluation sampling only); the 196-site against 4-site comparison changes learning rate too.
- **Use for us:** transplanting scale gains is not new, so do not present the swap operation itself as a contribution.
  A within-layer group shuffle is a cheap possible control.

### 6.2 SALTQ (arXiv 2612.24385v1). Closest on "which stored parameters", at 2 bits

- **Setup:** supervised task fine-tuning (not teacher distillation) of Llama-2-7B and Qwen2.5-32B, INT2 g32. Trains
  latent weights and scales in the 128 or 256 input columns per layer with the largest activation energy, and only
  zero points elsewhere. Reference is an FP16 QLoRA model; floor is its GPTQ re-quantization.
- **Measured, INT2 GSM8K, three seeds (Table 20), Llama-2-7B:** floor 21.00, scales only (PEQA) 52.74, zero-point
  shifts through low-rank factors (QA-LoRA) 53.22, SALTQ 56.40, reference 57.42. Qwen2.5-32B: 61.51, 83.19, 83.32,
  89.38, 92.04.
- **Measured, placement (Llama-2-7B commonsense average, seed 0):** zero points only 72.69, adding 256 trainable
  salient columns 74.85, random columns (128) add 0.38 over none (Figure 5, Table 14). Training all weights
  (LR-QAT, EfficientQAT) is not clearly better (Table 5).
- **So:** at 2 bits with frozen codes, training one group field alone already recovers much of the loss on these
  tasks. SALTQ, which also regenerates codes in a few percent of weights, is a few GSM8K points higher; that is a
  comparison between methods, not an ablation of codes.
- **Our swap-and-refit:** not answered. Methods are compared by training each, not by swapping fields; salient codes
  and salient scales are never separated.
- **Our on-policy question:** not addressed.
- **Stated limits:** weight-only task adaptation with high-precision activations; frozen dense codes may limit INT2
  accuracy; initialization depends on task-balanced calibration data.
- **Use for us:** zero points are a third candidate field. In OnQ's 1.7B pair they do not change (our S0), so they
  cannot explain that pair's gap, but it does not follow that training them would not help our arms. Their gradient
  form suggests continuous zero points (our inference), while our format stores 2-bit ones.

### 6.3 ConciseQuant (arXiv 2612.24291v1)

- **Measured:** Qwen3.5-9B, W4A4, MATH-500, offline. A learned rotation plus one re-quantized projection raises
  strict accuracy from 48.2 to 56.4; 78% of the net gain is traces that now finish. The second step changes
  9,061,187 of 50,331,648 codes in that one projection.
- **2-3 bit parameters, our two questions:** nothing. No recovery training and no split of codes against scales.
- **Stated limits (section 6):** one model, W4A4, one benchmark, one token budget, one sampling seed, start of step
  two chosen from the step-one sweep; no random-direction or symmetric-loss controls.

### 6.4 Think-Budget (arXiv 2612.12635v1)

- **Measured:** W4A4 Qwen3.6-27B and DeepSeek-V4-Flash. Forcing the end-of-thinking token at a budget, plus a
  no-recheck prompt, shortens thinking by 24-43% with equal or better accuracy. Speedups are estimated from token
  counts, not timed.
- **Stored parameters, our two questions:** nothing; no weight or quantization parameter is changed.
- **Stated limits:** no limitations section. It notes greedy decoding is not reproducible on their stack and that the
  no-recheck prompt alone still leaves truncations; adaptive triggers are future work.

### 6.5 FisherQuant (arXiv 2612.33476v1)

- **Measured:** 3-bit affine group-32, Qwen3-8B and Qwen3.5-35B-A3B, AIME, no training. Choosing block scales by a
  trajectory-Fisher weighting instead of plain squared error, on the same grid, moves Pass@1 from 34.17 to 62.29 (8B)
  and 65.42 to 80.42 (35B) (Table 1). Restoring about 4% of weights to BF16 helps far more in the always-active dense
  modules than in routed experts (82.08 against 25.83, Table 3). A teacher-forced end-of-thinking probe does not
  predict free-generation closure (Table D.1).
- **So:** at 3 bits, the choice of scales (with the codes that follow from them) matters a lot before any recovery.
  Codes and scales change together, so it does not say which of the two carries it.
- **Our swap-and-refit:** not answered; its interventions are over which modules, not which field.
- **Our on-policy question:** not addressed.
- **Stated limits (section 8):** linear weights and dynamic activations only; HiFloat4 is fake-quantized; the MoE model
  is tested on 3-bit weight-only; the block-wise diagonal proxy trails sequential GPTQ on dense 8B.
