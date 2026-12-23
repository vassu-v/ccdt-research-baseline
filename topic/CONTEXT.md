# Topic B: Efficient 2-bit quantization that keeps reasoning

## Question
2-bit weight quantization now holds up on perplexity, but long-chain reasoning
collapses (the coordinator's note: best 2-bit Qwen3-8B about 44 AIME vs 72 at
full precision, per OnQ arXiv 2610.29378; to be verified). The most accurate
2-bit methods (QTIP trellis codes, AQLM, vector quantization) need complex,
slow kernels; the simple scalar ones (GSQ, GPTQ variants) trail them.
**Is there a method that is both cheap (scalar or near-scalar codes, standard
kernels, single-GPU calibration in hours) and keeps reasoning accuracy at
2 bits?**

## Angles to evaluate (to be refined by the survey)
- Why reasoning breaks at 2 bits when perplexity doesn't: error compounding
  over long traces, fork-token damage, loss of RL-acquired behaviour (links
  to topic A).
- Calibration and objective: reasoning-trace calibration, KL on self-generated
  traces, token-weighted Hessians (crowded: RSQ, QWER, RECAP, FAQ).
- Cheap recovery: short distillation or QAT on self-generated traces at 2 bits
  (ParetoQ-style training does better than PTQ at 2 bits but costs GPU time).
- Format: scalar grids with learned non-uniform levels, incoherence
  processing (rotations) plus scalar codes, mixed 2/3-bit by fork sensitivity.

## Status
Initial scouting (docs/scouting/sub4-ptq.md) found 2-bit codebook research
compute-heavy and crowded. This branch's first job is a deeper landscape
survey focused on reasoning at 2 bits, then a hard gap check on the most
promising angle.

Update 2026-12-23: T1-T4 done. Chosen angle and gap verdict in `FINDINGS.md`; plan in
`EXPERIMENTS.md`; E1 notebook (`notebooks/E1_rotated_scalar_init.ipynb`) is ready for a free T4
and has not been run.

Update 2026-12-23 (later): E1 code now runs end to end on CPU with a tiny model and is split into stages
(`kaggle/topic-b-e1-{smoke,core,extra,e1b}.json`). No GPU run yet. Gap check round 2 in `FINDINGS.md` section 5.
