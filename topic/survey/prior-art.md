# Prior-art hunt (topic A): try to kill the open claim

Date: 2026-12-23. Claim under attack: for RL-tuned **reasoning** models under low-bit weight
quantization, measure in **output space**, with the **parent quantized the same way**, whether the
quantized child moves back toward its pre-RL parent, with **flip-to-parent counts**, **unbiased
nulls**, and **RL vs SFT from the same parent**. Also checked: parent-referenced token weights in
GPTQ, delta-preserving scale search, and the near-zero erasure mechanism of 2611.38614 applied to RL.

## Verdict: PARTLY DONE (confidence: medium)

No paper found in this search does the RL-reasoning experiment. But the general design is **not**
new, and the framing "quantization undoes post-training, so the model drifts to its parent" has
already been tested for instruction tuning. Claim the RL-reasoning measurement, not the design.

Wording that survives: *"For RL-tuned reasoning models, we measure along long traces how much of the
RL-vs-parent output difference survives low-bit weight quantization, against a parent quantized the
same way, margin-matched and real-error-derived nulls, and an SFT sibling. No paper doing this was
found in the logged search."*

## Changes to the verdict or plan (most important first)

1. **The reversion framing has a direct precedent.**
   [2608.06564](https://arxiv.org/abs/2608.06564) (v5) has a section "Base-build control on the
   offset" that states the hypothesis "quantization partially undoes instruction tuning, so the model
   drifts back toward its pretrained prior" and tests it with matched base builds (3-bit,
   whether-to-call decisions, four pairs). Base vs instruct offsets: Qwen2.5-7B -0.84 vs +0.20;
   Qwen2.5-1.5B -0.55 vs -0.59; Qwen3.5-4B +0.04 vs -0.34; Qwen3-1.7B not fittable. Their reading:
   an offset already present in bases cannot come from undoing tuning, though reversal may contribute
   in some models. It is first-token margins and instruction tuning: no RL, no long traces, no
   weight delta, no per-item child-minus-parent survival. FINDINGS must cite it.
2. **Quantizing both sides and reading the output difference is established.**
   [2612.06673](https://arxiv.org/html/2612.06673) runs the 2x2 (original/edited x full/quantized),
   defines the interaction (edited change minus original change), and reads it against repeat-run,
   sham and two-machine floors. Its edit is abliteration, not RL.
   [2611.00665](https://arxiv.org/html/2611.00665) quantizes the base and controls with the student
   and reports control-adjusted output and delta projection (>99% kept at 4-bit). Our "delta
   survival S" is this design applied per token.
3. **Flip-to-parent is confounded by margins (my inference).** At a position where argmax RL differs
   from argmax parent, the parent's token is likely the RL model's runner-up, so a small perturbation
   flips toward it without any pull to the parent. 2608.06564 and
   [2611.27155](https://arxiv.org/abs/2611.27155) (abstract) show flips concentrate at small margins
   and that margins shrink under quantization. A noise control matched to RTN is not matched to GPTQ.
   Add: (a) flip-to-parent binned by RL margin and by the parent token's RL rank; (b) the reverse
   count, quantized parent flipping to RL's token; (c) the nulls of
   [2611.22186](https://arxiv.org/html/2611.22186): shuffled, Gaussian, sign-flipped and scaled
   copies of the **real** rounding error, plus an 8-bit null. 2611.22186 finds shuffled and Gaussian
   errors average near zero while the real error's effect scales with its size and sign, so an
   unbiased-noise control alone cannot separate "toward parent" from "this build's own error".
4. **"Noise raises entropy at forks" is not safe to assume.**
   [2612.33476](https://arxiv.org/html/2612.33476) reports that MXFP4 RTN *lowers* entropy at
   high-entropy forks on Qwen3-8B (-0.193 nats at H >= 2). The hypothesis table in EXPERIMENTS.md
   says entropy rise at forks is present under both hypotheses.
5. **Calibration data is a length confound.** [2612.01177](https://arxiv.org/abs/2612.01177) is now
   v2 (2026-12-20), retitled and rewritten: on Qwen3-4B-Thinking at 3-bit, WikiText-calibrated GPTQ
   lengthens solved problems by about 0.69 on the log scale relative to self-trace calibration. FINDINGS and
   the landscape still describe v1. A "length moved back toward the parent" result under
   WikiText-GPTQ would be uninterpretable without the self-trace arm.
6. **Part (d) is partly touched.** [2504.04823](https://arxiv.org/html/2504.04823) already compares
   an RL model (QwQ-32B) with a distilled one (R1-Distill-Qwen-32B) that it says share a base:
   W3 g128 drops 5.4% vs 6.4%, KV3 2.5% vs 3.8%. Accuracy only; no quantized parent, no delta.

## Closest work

Overlap: **same / partial / -**. (a) parent quantized the same way, output space; (b) counts of
flips to the parent's answer; (c) nulls; (d) RL vs SFT from one parent; RL = RL-tuned reasoning.

| Paper | (a) | (b) | (c) | (d) | RL | What it lacks for us | Read |
|---|---|---|---|---|---|---|---|
| [2608.06564 Which Decisions Low-Bit Quantization Breaks](https://arxiv.org/abs/2608.06564) | partial | - | partial (label permutation) | - | - | Instruct vs base offsets only | abstract, base control, limitations |
| [2612.06673 Abliteration and Quantization](https://arxiv.org/html/2612.06673) | same design | - | partial (sham, repeat runs) | - | - | Weight edit; GGUF only | abstract, intro, related work, design, limitations |
| [2611.00665 Audit at the Precision You Deploy](https://arxiv.org/html/2611.00665) | partial | - | partial (shuffled, Gaussian, negated error) | - | - | One SFT preference, first token | intro, setup, parts of results |
| [2611.22186 Matched Perturbations](https://arxiv.org/html/2611.22186) | - | - | same, and stronger than ours | - | - | No fine-tuning delta or parent | abstract, intro, related work |
| [2511.15694 Quantization on LRM RL](https://arxiv.org/html/2511.15694) | - (base only at full precision) | - | - | - | same | Reward only | abstract, setup, Table 1 caption |
| [2602.02581 QuantLRM](https://arxiv.org/html/2602.02581) | - | - | - | - | partial | Accuracy only; uses the delta to quantize | method and results, in parts |
| [2603.22324 DAQ](https://arxiv.org/html/2603.22324) | - (base score at full precision) | - | - | - | - | FP8, SFT style score | method results, limitations |
| [2504.04823 Quantization Hurts Reasoning?](https://arxiv.org/html/2504.04823) | - | - | - | partial | partial | Accuracy only | summary, section 3.5 |
| [2611.38614 BF16 freezing and FP4](https://arxiv.org/html/2611.38614) | partial (unlearning) | - | partial (mask surgery) | - | - | No RL anywhere in the text | scope, mechanism lines |
| [2612.33476 FisherQuant](https://arxiv.org/html/2612.33476) | - | - | partial (mirror noise) | - | partial | Reference is BF16 of the same model | abstract, parts on forks and controls |

Abstract only, adjacent:
- [2511.07842](https://arxiv.org/abs/2511.07842) (CAQ/AAQ): PTQ loss that pulls to the aligned model and away from the pre-aligned one.
- [2509.18382](https://arxiv.org/abs/2509.18382): quantized length-RL model L1; no parent comparison found in the earlier landscape read (not re-read).
- [2601.14888](https://arxiv.org/abs/2601.14888): QAT for reasoning models; SFT and RL models with different parents.
- [2605.15138](https://arxiv.org/abs/2605.15138), [2605.02196](https://arxiv.org/abs/2605.02196): unlearning updates lost under 4-bit.
- [2611.32064](https://arxiv.org/abs/2611.32064), [2609.04526](https://arxiv.org/abs/2609.04526): merging a small update into a low-precision release deletes most of it (the dither protection does not apply when the base is already on the grid).
- [2606.15980](https://arxiv.org/abs/2606.15980), [2607.08734](https://arxiv.org/abs/2607.08734), [2602.06181](https://arxiv.org/abs/2602.06181): behaviour or probe changes under quantization.
- [2603.22446](https://arxiv.org/abs/2603.22446): base-vs-RL token swaps; no quantization.

**Not opened, could matter:**
- A blog post, `sotaaz.com/post/quantized-model-less-sure-en`. A web-search summary says a
  fine-tuned 4B model at 2-bit changed 66 answers, 44 of them to the base model's answer. That is an
  informal flip-to-parent count. The host is outside this session's allowed network, so none of it
  is verified, including whether the base was quantized or whether RL was involved.
- Kim, Jo and Kim, "Quantization does not undo abliteration" (ARTMAN workshop at ACSAC 2026), known
  only through 2612.06673's summary: a weight-space signal-to-noise analysis like our dither argument.

## Follow-on methods

| Idea | Closest found | Verdict |
|---|---|---|
| GPTQ Hessian weighted by KL(RL \|\| parent) | 2612.01177 (KL to the model's own full precision), [2503.01820](https://arxiv.org/abs/2503.01820) RSQ (attention), [2601.11663](https://arxiv.org/abs/2601.11663) (gradient sensitivity, simulations; abstract), 2511.07842 (parent-contrastive loss, not GPTQ weights), 2612.33476 (fork sensitivity without a parent) | Parent-referenced GPTQ weights **not found**; a small step from each. Must beat cheaper weightings to matter |
| Delta-preserving scale search at INT4/INT3 | 2603.22324 (FP8; names INT4/INT3 and math as future work); [2609.04526](https://arxiv.org/abs/2609.04526) trains scales only, FP4, LoRA (abstract) | **Not found** at INT bits. Incremental unless E1 shows erasure |
| Near-zero erasure (2611.38614) applied to RL | 2611.38614 (unlearning; its text never mentions RL); [2605.20402](https://arxiv.org/abs/2605.20402) "deadzone" in MXFP4 RL *training* (abstract); [2602.03839](https://arxiv.org/abs/2602.03839) about 99% of per-step RL updates vanish in a BF16 cast (abstract) | **Not found** for deployment quantization of RL models |

Two notes on the near-zero route:
- In 2611.38614 the confinement to near-zero weights is caused by BF16 round-to-nearest writeback
  during training (per FINDINGS and the paper's title and summary). Whether it applies depends on how
  each RL checkpoint was trained; I did not check this for DeepScaleR, Oat-Zero or L1.
- From reading `scripts/e1_reversion.py`: `rtn_int` uses a rounded integer zero-point, so its grid
  contains exact zero and near-zero weights all sit in the zero cell. The A2 measure (T vs dither T)
  can therefore show the effect for INT RTN as well as for FP4.

## Baselines E3 must beat

Same bit budget, group size and calibration token budget; 3 calibration draws.

1. RTN; AWQ.
2. GPTQ on WikiText-2/C4.
3. GPTQ on self-generated RL traces, and a mixed set (2612.01177 v2: a quarter of self traces keeps
   length within 8% of full precision). RECAP-style calibration ([2610.15259](https://arxiv.org/abs/2610.15259), not re-opened here).
4. QWER-CL weights, KL(FP || quantized) on traces.
5. FisherQuant (2612.33476): fork-targeted 3-bit, the nearest competitor in purpose. Code
   availability not checked; if reimplemented, label it so.
6. QuantLRM.
7. DAQ ported to INT.
8. CAQ-style parent-contrastive loss, if the method is pitched as parent-referenced.

Ablations that show the parent reference itself does something (my suggestions):
- same weights shuffled across tokens;
- weights = RL token entropy, no parent needed (the cheap alternative);
- KL(FP || quantized) instead of KL(RL || parent).

Diagnostic controls for E1: dither, size-matched noise, shuffled / sign-flipped / scaled real error,
8-bit null, margin-binned and reverse-direction flips.

## Limits of this search

- Not used: Semantic Scholar, OpenAlex, citation-graph snowballing, patents, non-English venues.
  OpenReview only through web search. One web search engine, the arXiv API, Hugging Face paper search.
- arXiv API relevance search returns at most 25 hits per query here; I screened titles, then
  abstracts of the likely ones. Most HTML reads were targeted by keyword, not cover to cover.
- December 2026 preprints in this area appear weekly (2612.33476 is dated 2026-12-20). Re-run before
  writing the contribution claim.
- "Not found" means not found in this search, not that it does not exist.

## Query log

### WebSearch (14)

1. quantization pushes RL reasoning model back toward base model; PTQ reverses RLVR updates, quantized base comparison
2. quantization, RL reasoning model, flip rate of tokens, base vs RL disagreement after GPTQ
3. does quantization remove fine-tuning; quantized fine-tuned model behaves like base (LoRA, DPO, GRPO, 4-bit)
4. OpenReview 2026: quantization undoes RL, "pre-RL" checkpoint, loses RL-specific behaviors
5. RL vs SFT models from the same base, sensitivity to quantization
6. quantization erases safety alignment, revert to base; quantized base vs instruct, difference-in-differences
7. calibration weighted by KL between fine-tuned and base tokens, GPTQ
8. preserving weight delta from base: scale search on delta cosine, INT4
9. RL parent reference, KL at fork tokens, quantized RLVR revisits base choices
10. RLVR updates on low-magnitude weights, quantization zero level erases them
11. margin shrinkage, quantized fine-tuned model reverts to base answer on flipped questions
12. quantization wipes out RL gains; RL model behaves like SFT model after quantization
13. the sotaaz blog post by name (no match)
14. OpenReview 2027 submission: quantization undoes RL toward base, delta survival

### Hugging Face paper search (hf_fs, 11; one returned an error)

quantization undoes RL fine-tuning; delta-aware quantization preserves update; PTQ RL vs SFT
fragility; quantization erases near-zero updates; quantized reasoning vs base before RL;
parent-referenced token-weighted GPTQ; quantization flips decisions back to pretrained behaviour;
decision margins; near-zero weights erase RL updates; decision margins (ID lookup failed);
RL-trained reasoning forks low-bit.

### arXiv API (101; "-> n" is total hits; "[by date]" = newest first)

```
all:quantization AND all:"reinforcement learning" AND all:"base model" AND cat:cs.LG -> 7
all:quantization AND all:RLVR -> 10
all:quantization AND all:GRPO -> 26
all:"post-training quantization" AND all:"reasoning models" AND all:"reinforcement learning" -> 2
abs:quantization AND abs:"base model" AND abs:revert -> 1
abs:quantization AND abs:reversion AND abs:"language model" -> 31
abs:quantization AND abs:"fine-tuning" AND (abs:erase OR abs:erases OR abs:undo OR abs:undoes) -> 6
abs:quantization AND abs:"pre-trained model" AND abs:"fine-tuned model" AND abs:behavior -> 0
abs:quantization AND abs:"reinforcement learning" AND abs:"language models" [by date] -> 91
abs:quantization AND abs:"reasoning" AND abs:"parent" [by date] -> 9
abs:quantized AND abs:"model diffing" -> 0
abs:quantization AND abs:RLHF AND abs:lost -> 0
abs:quantization AND abs:"instruction-tuned" AND abs:"base model" AND abs:behavior -> 0
abs:quantization AND abs:"base and instruct" -> 7
abs:quantization AND abs:"fine-tuning" AND abs:"toward" AND abs:"base model" -> 4
abs:quantization AND abs:"fine-tuning gains" -> 1
abs:quantized AND abs:"fine-tuned behavior" -> 1
abs:quantization AND abs:"behavioral drift" AND abs:"fine-tuning" -> 0
abs:quantization AND abs:"DPO" AND abs:"degrades" AND abs:alignment -> 1
abs:quantization AND abs:"delta" AND abs:"reasoning" AND abs:"reinforcement" -> 0
abs:"low-bit" AND abs:"reinforcement learning" AND abs:"fragile" -> 0
abs:quantization AND abs:"small weight updates" -> 0
abs:quantization AND abs:"weight updates" AND abs:"reinforcement learning" AND abs:lost -> 0
abs:quantization AND abs:unlearning [by date] -> 33
abs:quantization AND abs:"reasoning models" [by date] -> 55
abs:quantization AND abs:"fine-tuned models" AND abs:robustness [by date] -> 5
abs:quantization AND abs:"fork tokens" -> 0
abs:quantization AND abs:"high-entropy" AND abs:"reinforcement" -> 0
abs:quantization AND abs:"merged" AND abs:"LoRA" AND abs:"survive" -> 1
abs:quantization AND abs:"training-induced" AND abs:update -> 1
abs:quantization AND abs:"post-training update" -> 0
abs:"delta-aware" AND abs:quantization -> 1
abs:"fine-tuning-aware" AND abs:quantization -> 2
abs:quantization AND abs:"base model" AND abs:"fine-tuned model" AND abs:"calibration" -> 0
abs:"GPTQ" AND abs:"token importance" -> 1
abs:"GPTQ" AND abs:"token weighting" -> 2
abs:quantization AND abs:"token-weighted" -> 2
abs:quantization AND abs:"importance-weighted" AND abs:calibration -> 4
abs:quantization AND abs:"contrastive" AND abs:"aligned" AND abs:"calibration" -> 5
abs:quantization AND abs:"scale search" AND abs:"fine-tuning" -> 0
abs:quantization AND abs:"near-zero weights" AND abs:"fine-tuning" -> 0
abs:quantization AND abs:"SFT" AND abs:"RL" AND abs:robust -> 2
abs:quantization AND abs:GRPO AND abs:SFT AND abs:fragile -> 0
abs:"quantization" AND abs:"distillation and reinforcement learning" -> 2
abs:quantization AND abs:"L1" AND abs:"length control" -> 0
abs:quantization AND abs:"DeepScaleR" -> 1
all:quantization AND all:"DeepScaleR" -> 1
abs:pruning AND abs:RLHF AND abs:undo -> 0
abs:compression AND abs:"base model" AND abs:"reinforcement learning" AND abs:"reasoning" AND abs:pruning -> 1
abs:quantization AND abs:RLVR AND abs:pruning -> 0
abs:quantization AND abs:"instruction tuning" AND abs:"base model" -> 6
abs:quantization AND abs:alignment AND abs:"pre-training priors" -> 0
abs:quantization AND abs:lineage AND abs:"fine-tuned" -> 4
abs:"model diffing" AND abs:quantization -> 0
abs:quantization AND abs:"persona" AND abs:"fine-tuning" -> 2
abs:quantization AND abs:"emergent misalignment" -> 0
abs:quantization AND abs:"subliminal" -> 2
abs:quantization AND abs:hallucination AND abs:"reinforcement learning" -> 2
abs:quantized AND abs:"reinforcement learning" AND abs:reasoning AND abs:"post-training" [by date] -> 14
ti:abliteration AND ti:quantization -> 1
all:"matched perturbation" AND all:quantization -> 2
abs:quantization AND abs:"matched noise" -> 0
abs:quantization AND abs:"noise floor" AND abs:"language model" -> 4
abs:quantization AND abs:"matched random" AND abs:perturbations -> 0
abs:quantization AND abs:interaction AND abs:"base model" AND abs:edit -> 0
abs:quantization AND abs:"decision margins" -> 6
abs:quantization AND abs:"isotropic noise" AND abs:refusal -> 0
abs:quantization AND abs:"first-token" AND abs:flips -> 3
abs:quantization AND abs:"noise" AND abs:"flips" AND abs:"full precision" AND abs:margin -> 3
abs:quantization AND abs:"weight noise" AND abs:"language models" AND abs:behavior -> 0
abs:"base-model-guided" AND abs:quantization -> 0
abs:quantization AND abs:"guided by the base model" -> 0
abs:quantization AND abs:"reference model" AND abs:"fine-tuned" AND abs:weights -> 0
abs:quantization AND abs:"task vector" AND abs:"fine-tuning" -> 3
abs:quantization AND abs:"weight difference" AND abs:"fine-tuned" -> 0
abs:quantization AND abs:"update direction" AND abs:"language model" -> 0
abs:quantization AND abs:"preserve" AND abs:"fine-tuning direction" -> 0
abs:GPTQ AND abs:"reasoning" AND abs:"reweight" -> 0
abs:GPTQ AND abs:"Hessian" AND abs:"divergence" AND abs:tokens -> 0
abs:quantization AND abs:"per-token" AND abs:"KL" AND abs:calibration -> 2
ti:quantization AND abs:"reinforcement learning" AND abs:"reasoning" -> 15
ti:quantization AND abs:"fine-tuned" [by date] -> 314
ti:quantization AND abs:"reasoning" [by date] -> 334
abs:quantization AND abs:"reward" AND abs:"fine-tuned" AND abs:diffusion AND abs:preference -> 0
abs:quantization AND abs:"preference alignment" AND abs:lost -> 0
abs:quantization AND abs:"RL fine-tuning" AND abs:gains -> 0
abs:quantization AND abs:"reinforcement learning fine-tuning" AND abs:degradation -> 0
abs:quantization AND abs:"vision-language-action" AND abs:"reinforcement learning" AND abs:"fine-tuning" -> 2
abs:"post-training quantization" AND abs:"RLHF" -> 1
abs:"post-training quantization" AND abs:"reward model" AND abs:"reinforcement" -> 0
abs:quantization AND abs:"calibration" AND abs:"sycophancy" -> 0
abs:distillation AND abs:"base model" AND abs:"RL model" AND abs:"divergence" AND abs:weight AND abs:tokens AND abs:quantization -> 0
abs:quantization AND abs:"sign preservation" -> 8
abs:quantization AND abs:"delta" AND abs:"cosine" AND abs:"scale" -> 0
all:"delta-aware quantization" -> 1
abs:quantization AND abs:"on-grid" AND abs:"adapter" -> 62
abs:quantization AND abs:"merging" AND abs:LoRA AND abs:"4-bit" AND abs:lose -> 0
abs:quantization AND abs:"zero-point" AND abs:"fine-tuning updates" -> 1
abs:quantization AND abs:unlearning AND abs:"magnitude" AND abs:"zero" -> 1
abs:quantization AND abs:"reinforcement learning" AND abs:"reasoning models" [by date] -> 7
abs:quantization AND abs:"base model" AND abs:"post-training" [by date] -> 31
```
