# Which stored parameters carry 2-bit reasoning recovery? A diagnostic, with accuracy against training budget

Status: skeleton (2026-12-23). Written: related work (section 2), the weight comparison (section 4) and the methods in 6.1 and 7.1.
No accuracy has been measured by us. S1 has no results. Numbers quoted from papers are theirs, not ours.

Working venue guess: workshop or TMLR (our judgement, not a plan of record).

## Abstract

*Empty. Write after S1, the swap factorial and the budget runs.*

## 1. Introduction

*To write after results. Planned content:*

- At 2 bits, closed-form quantization loses most long-chain reasoning accuracy; training can recover much of it.
- A quantized linear layer stores integer codes, one scale and zero point per group, and the model keeps RMSNorm gains.
  We ask which of these carry the recovery, and how accuracy grows with training budget.
- This is a diagnostic paper. We do not claim a new quantization method.
- Scales against norm gains has been measured before for offline recovery (section 2). It is not our headline.

## 2. Related work

Figures in this section are the cited authors' own, under their own protocols. Do not compare across papers.
"Opened" status follows our repository notes; several pages were read only in part, or on a paper mirror.

### 2.1 Recovering 2-bit reasoning

OnQ (arXiv 2610.29378) calibrates block by block, then trains latent weights and scales together by on-policy
distillation. In its Table 1, Qwen3-1.7B on MATH-500 goes from 2.53 (GPTQ, 2-bit) to 69.33, against 90.13 at BF16.
It does not split which parameters did the work, and we found no report of compute hours.

ThinkBit (arXiv 2610.34886) searches codes, then recalibrates scales and RMSNorm gains with codes frozen, then runs
quantization-aware training that moves all three, all with offline distillation. It names on-policy distillation as
future work. For recalibration on Qwen3-1.7B, its Table 8 (v2 PDF) gives sampled MATH-500 of 34.0 with gains only,
48.5 with scales only and 47.5 with both. It also reports that better codes matter after scales are retrained
(47.2 against 22.8, Table 9), and that moving codes beats frozen codes by much more at 1.7B than at 8B or 14B
(section 5, 500 MATH training problems). It does not swap all codes and all scales between two checkpoints, and
does not report a matched-budget curve of frozen against moving codes, as far as the text we read shows.

A study of quantization-aware training for reasoning (arXiv 2601.14888) reports that R1-Distill-Qwen-1.5B at 2 bits
gets 3.67 on MATH-500 with GPTQ and 55.00 after its training, against 84.40 at full precision.
OnlineQAT (arXiv 2610.09346) and "Train Where the Quantized Model Goes" (arXiv 2609.26708) study on-policy
distillation for low-bit models. The latter reports that a round-to-nearest start gives no useful rollouts.
ReasoningQAT (Okoshi et al., ICLR 2026) is another training baseline. Our notes disagree on whether its PDF was
opened, so we treat it as **not opened** and quote no figure from it.

### 2.2 Training a small set of stored parameters

Training only quantization scales with codes frozen is established: PEQA (arXiv 2305.14152; abstract and
introduction read) and the step-size stage of EfficientQAT (arXiv 2407.11062). EfficientQAT argues that at very low
bit widths the loss cannot be fully recovered with so few trainable parameters. ParetoQ (arXiv 2502.02631) studies
how the training behaviour changes at 2 bits and below.

Beyond 4 Bits (arXiv 2610.28537) studies recovery with codes or codebook assignments frozen, mainly for vector
codebooks, and plots accuracy against training compute. **Its v1 only** (Appendix A.7) reports a scalar 2-bit
Phi-4-mini, rotated and then GPTQ-quantized, where training only group scales did not rescue the model. v2 removed
the result and states no reason, so we do not build on it. It differs from our setting in model, data (offline web
text), loss and trainables (no norm gains).

A study of scale calibration on Qwen3-1.7B and Llama-3.2-3B at 3 bits (arXiv 2610.22771) installs relative scale
gains learned on one representation (full precision or INT3) into the other with codes and zero points frozen, and
finds that much of the text-loss gain carries over. It moves scales only, not codes, and has no reasoning evaluation.
So transplanting stored parameters is not new in itself.

SALTQ (arXiv 2612.24385) fine-tunes at 2 bits by training latent weights and scales in a few high-activation columns
and only zero points elsewhere. In its three-seed table for Llama-2-7B, GSM8K is 21.00 after re-quantization, 52.74
with scales alone, 56.40 with its method and 57.42 for its FP16 reference. It compares training recipes on supervised
data; it does not swap fields between checkpoints or distil on-policy.

### 2.3 Better starting points and other 2-bit formats

Incoherence processing by Hadamard or learned rotations is used by QuIP# (arXiv 2402.04396), HIGGS (arXiv
2411.17525), QuaRot (arXiv 2404.00456) and HARP (arXiv 2605.29843). Vector and trellis codes such as QTIP (arXiv
2406.11235) and AQLM (arXiv 2401.06118) are strong at 2 bits but need other decoding kernels. GSQ (arXiv 2604.18556)
is a strong scalar method. We read several of these only in part and take no reasoning figure from them.

### 2.4 How low-bit reasoning fails

Loops and failure to terminate are prominent. One study of 2-bit failure modes (arXiv 2606.02011) reports that loop
rate tracks accuracy loss. Work at 3 and 4 bits reports longer or weaker reasoning (arXiv 2504.04823, 2606.00206).
We therefore report termination and length beside accuracy.
At 4 bits, ConciseQuant (arXiv 2612.24291) reduces unfinished traces during post-training quantization, and
Think-Budget (arXiv 2612.12635) forces the end of thinking at decoding time without changing weights. At 3 bits,
FisherQuant (arXiv 2612.33476) reports large AIME gains from choosing block scales by a trajectory-sensitivity
weighting, with no training; codes and scales change together there.

### 2.5 What is not settled

In a limited search we did not find a code and scale swap between a calibrated and a recovered checkpoint measured on
reasoning, or the same attribution for an on-policy checkpoint. Confidence is medium-low; this is not a priority claim.

The five papers 2610.22771, 2612.24385, 2612.24291, 2612.12635 and 2612.33476 were read in full from their PDFs; none
answers either question (notes: `topic/survey/closest_two.md`, section 6).

## 3. Setup

- **Model:** Qwen3-1.7B; 196 linear layers, 1,409,286,144 quantized weights, 11,010,048 groups of 128.
- **Format:** 2-bit asymmetric scalar codes, one fp16 scale and one 2-bit zero point per group (2.14 bits per weight
  on quantized layers). Embedding and norms stay in higher precision.
- **Start checkpoint** ("calibrated"): `BoyuannnZ/w2_1.7`. **Recovered checkpoint:** `BoyuannnZ/OnQ-Qwen3-1.7B-W2`.
  **The uploader is not verified as the OnQ authors.** Verify before submission, or say so in the paper. Partial
  evidence for the 1.7B recovered file only: our notes record identical checksums under the namespace the OnQ README links.
- **Planned evaluation:** MATH-500 problems, temperature 0.6, top-p 0.95, 8k token cap, early loop stop, one scorer
  for all arms. This differs from OnQ's decoding, so its checkpoint is re-measured, not quoted.

## 4. What changed between the two checkpoints (S0)

S0 ran on CPU (`scripts/s1_run.py`, `s0()`; outputs in `results/s0-local/`). It compares stored weights only.
**It says nothing about accuracy, or about which change matters for it.**

### 4.1 Method

Codes of the start checkpoint come from its latent weights, scales and zero points. The recovered checkpoint is stored
as dense fake-quantized weights, so its codes and scales are reconstructed group by group: a candidate is accepted if
all values fall on a 2-bit grid (tolerance 0.02 of a step). The start zero point is tried first, and among valid
scales the one closest to the start scale is taken.

### 4.2 Results

| Quantity | Value |
| --- | --- |
| Recovered groups that fit a 2-bit grid (rounded) | 100% |
| Zero points unchanged | 100% |
| Codes unchanged | 92.9% |
| Median relative change in group scale | 5.1% |
| Squared weight change explained by rescaling the start codes (best fit per group) | 5.4% |
| RMSNorm gain tensors that differ | 111 of 113 |
| Largest relative change in a gain | 2.2% |
| Embedding | identical |

Changed codes by layer type (unweighted mean over the layers of that type):

| Layer | down | up | gate | k | q | o | v |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Codes changed (%) | 8.7 | 7.0 | 6.6 | 6.4 | 6.3 | 6.2 | 5.7 |

Averaged over each block, the changed share runs from about 5.5% to 7.6%, so changes are not confined to a few blocks.
The quantized layers take 377 MB (codes, scales, zero points); with one fp16 embedding the model is about 1.00 GB.

### 4.3 Reading and limits

- In weight space, rescaling the start codes accounts for little of the difference; most of it is codes moving.
- This does not rank codes against scales for accuracy. A small scale change can have a large effect on outputs, and
  ThinkBit reports scales that help output divergence while not improving the weight fit.
- The gains differ, although our notes read OnQ as training weights and scales only. The cause is unknown; check it
  together with the provenance. It does mean gains can be swapped as a third factor.
- Reconstruction prefers the start's zero point and scale where a group allows several. 99.92% of groups use all four
  levels in both checkpoints, which makes the choice unique, so this can affect at most about 0.08% of groups.
- One checkpoint pair at one model size.

## 5. Harness validity and free controls
One seed, MATH problems (level-stratified subset of 200), temperature 0.6, top-p 0.95, 8,192-token cap, a trace counts
only if it finishes with the right answer. Source: `results/qr-topic-b-s1/` (2026-12-23, Kaggle T4 x2).

| Model | n | Accuracy | Traces that loop |
| --- | --- | --- | --- |
| Full precision (FP16) | 200 | 80.0% | |
| Calibrated 2-bit start | 200 | 0.0% | 98.5% |
| Same traces, answer forced | 200 | 33.5% | |
| Rotated GPTQ 2-bit | 200 | 7.0% | 84.5% |

- Rotated GPTQ minus the calibrated start: +7.0 points (paired 95% CI 3.5 to 10.5).
- Forced answer minus free generation on the start: +33.5 points (95% CI 27.0 to 40.0). The forced answer is a
  diagnostic, not a usable decoding method.
- The recovered checkpoint (completed later, `results/qr-topic-b-s2-swap/`): 115 of 200 (57.5%), 57.5 points above
  the calibrated start.
- Closed-form refit of the scales on the start's codes: 0 of 200, no trace finishes.

**Which part of the recovery matters.** All eight codes x scales x norm-gains cells plus three refits, 200 problems each,
one seed, sampled per batch (pairing is by problem only). Source: `results/qr-topic-b-s2-swap/e1_results/decision_s2.json`.

| Codes | Scales | Norm gains | Correct | Finished |
| --- | --- | --- | --- | --- |
| start | start | start | 0.0% | 0.0% |
| start | start | OnQ | 0.0% | 0.0% |
| start | OnQ | start | 0.0% | 0.0% |
| start | OnQ | OnQ | 0.0% | 0.0% |
| OnQ | start | start | 40.5% | 49.0% |
| OnQ | start | OnQ | 40.0% | 46.5% |
| OnQ | OnQ | start | 57.5% | 61.0% |
| OnQ | OnQ | OnQ | 57.5% | 64.5% |
| start | closed-form refit | start | 0.0% | 0.0% |
| OnQ | closed-form refit | start | 12.5% | 25.0% |
| OnQ | closed-form refit | OnQ | 9.0% | 25.5% |

Pre-registered analysis (`topic/EXPERIMENTS.md`), gap 57.5 points (95% CI 50.5 to 64.5), CIs by resampling problems:

- Shapley share of the gap: codes 0.85 (0.80 to 0.91), scales 0.15 (0.11 to 0.19), gains 0.00 (-0.04 to 0.03).
  Codes x scales interaction 0.30 (0.22 to 0.38). Gains are negligible.
- Refit control: with scales fitted by closed form, OnQ's codes give 0.22 of the gap (0.14 to 0.30).
- Verdict under the pre-registered rule: the swaps point to the codes, but the refit says the codes do not suffice
  under a generic scale fit. The two disagree, so **we make no single-location claim**. What the cells do show: OnQ's
  scales or gains on the start's codes restore nothing, and OnQ's codes and scales together restore all of the gap.

Where the changed codes are (CPU, weights only, `results/s0-local/code_change_map.json`): 65% of OnQ's code changes
are among the 12.8% of weights whose start latent lies within 0.05 code steps of a rounding boundary, and 83% among
the 21% within 0.1. This is a property of the two checkpoints; it does not yet show that those changes are the ones
that restore behaviour.

Where traces end (`results/qr-topic-b-s1/termination.json`): FP16 finishes 166 of 200 and is right on 96% of those.
The calibrated start finishes none (161 stopped as loops, median 3,840 tokens; 39 reached the cap). Rotated GPTQ
finishes 38 (median 410 tokens), 37% of them right. With a forced answer the start is right on 39% of the problems FP16
solves and 12.5% of those it does not.

Reading: in this setting the start fails mainly by not finishing. This is one model and one protocol; the start was
published with a different sampling protocol and token cap, which we have not reproduced.

## 6. Where the recovery is stored

*Empty. Filled by the swap-and-refit factorial (`scripts/s2_swap.py`, `kaggle/topic-b-s2-swap.json`; about 3.8
T4-hours, estimate; not run). Runs after S1 and only if the gap is at least 15 points.*

### 6.1 Method: swap and refit (not yet run on a GPU)

A cell takes its integer codes, group scales and RMSNorm gains each from the start (0) or recovered (1) checkpoint.
Zero points follow the codes. Recovered codes and scales are the reconstruction of section 4.1. No cell is trained.
All eight cells use the same level-stratified set of 200 MATH-500 problems and one scorer. Four cells and the
start-code refit are reused from S1; its two swap cells cover 100 problems, and S2-swap generates the other 100.

Each factor gets its Shapley value over the eight cells, reported in points and as a share of the recovered-minus-start
gap. The codes x scales interaction is averaged over the two gain settings. Intervals are 95% percentile bootstraps
over problems (10,000 draws). The sampler is seeded per run, not per problem, so arms do not share random numbers.

The refit keeps a cell's codes and zero points and solves, for each output row, for the group scales that best match
the full-precision layer output on 32 calibration sequences of 2,048 tokens, with full-precision inputs to each layer
and a small ridge (1e-4) toward the start scales. It is run on start codes and on recovered codes. The difference in
accuracy between the two, with start gains, over the gap, is the code effect under a generic scale fit.

## 7. Accuracy against training budget

*Empty. Filled by the training screen, E2 stage S2 (`kaggle/topic-b-e2-s2.json`; about 11 T4-hours, estimate; not run).*
### 7.1 Method: two on-policy arms (not yet run on a GPU)

Both arms start from the calibrated checkpoint, without rotation, with Qwen3-1.7B as teacher. Zero points, embedding
and output head stay fixed. In each round the current student samples responses to 32 math prompts (temperature 0.6,
top-p 0.95, loop stop; cap 2,048 tokens for 8 rounds, then 4,096 for 8, then 8,192), and takes 8 AdamW steps of 4
responses each. The loss is a Dynamic KL over the union of teacher and student top-20 tokens plus a remainder bucket,
averaged over response tokens. Weight decay is zero and the clipping norm is 1. Training prompts come from
OpenR1-Math, dropping any that share a 10-word run with a MATH-500 problem.

**Scales and gains.** Codes are frozen. Each group scale is `s0 * exp(theta)`; theta and the RMSNorm gains train.
The theta learning rate is the one of 3e-4, 1e-3, 3e-3 with the lowest held-out loss after an offline pass over teacher
traces. The gain learning rate is 1e-5. The run stops after the round that reaches 3.4 million response tokens.

**All latents.** The full-precision latent weights of the start train as well, with codes
`clamp(round(latent / s) + z, 0, 3)`. A latent gets the weight gradient straight through while `latent / s + z` is in
[0, 3], and none outside. The scale gradient is the same plain derivative of
`s * code` as in the first arm, so the two differ in which tensors train. The latent learning rate is chosen from 1e-6, 5e-6, 2e-5 in the same offline way, with the first arm's
theta rate. Latent gradients are clipped separately. The arm uses the first arm's prompt order, seeds and token target,
but samples from its own student, so the training tokens differ.

**Evaluation.** Each arm is scored on the same 200 problems at the end and on the first 100 of them near half budget.
The first arm is also scored with each layer's theta replaced by its mean. With `A` the accuracy,
`rho = (A_arm - A_start) / (A_recovered - A_start)`. One training seed, so this is a screen and not evidence.
Kill and go rules: `topic/reviews/method_redteam_and_e2_plan.md`, section 2.

## 8. Confirmation across seeds

*Empty. Filled by E2 stage S4, only if S2 returns GO: three training seeds per trained arm, all 500 MATH problems,
plus a small non-math check.* If S2 returns KILL or GRAY, delete this section and report the diagnostic.

## 9. Ablations

### 9.1 Does a rotated start help?

*Empty. Filled by E1 on R1-Distill-Qwen-1.5B (`kaggle/topic-b-e1-*.json`; not run) and the rotated arm of S1.
Drop from the paper if rotation is dropped.*

### 9.2 On-policy against offline data

*Empty. Filled by E2 stage S3, only after an S2 GO.*

## 10. Limitations

*To complete with results. Known now:*

- Released checkpoints with an unverified uploader; we did not control how they were trained or with what budget.
- One model size; prior work suggests the answer changes with size.
- Accuracy will come from fake-quantized weights, not a packed 2-bit kernel. We claim no speedup.
- Swapped parameters were not trained together, so a weak hybrid does not by itself locate the information.
- MATH problems may be in the base model's training data.

## 11. Conclusion

*Empty.*

## Appendix note: re-rounding control (weight space only)
Rounding the start latents with the recovered scales and zero points reproduces 56% of the changed codes
(`results/s0-local/rerounding_control.json`); 99% of changed codes move one step toward the start latent. The share
of weight change not explained by rescaling is therefore expected from boundary flips and does not show which part
matters for accuracy.
