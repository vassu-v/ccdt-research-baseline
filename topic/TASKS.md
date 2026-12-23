# Tasks (topic A)
- [x] T1 Landscape survey: quantization x reasoning/RL models, delta-aware compression, quantization undoing fine-tuning/unlearning/safety. Output topic/survey/landscape.md
- [x] T2 Gap check: hunt for any paper that measures RL-delta erasure or reversion to the parent under PTQ. Output topic/FINDINGS.md (verdict: open / partly done / done)
- [x] T3 Verify model pairs on Hugging Face (parent -> RL child), sizes, licences. Output topic/MODELS.md
- [x] T4 Experiment plan with kill/go rules and power. Output topic/EXPERIMENTS.md
- [x] T5 Notebook E1 (weights + teacher-forced reversion; Kaggle T4). Output notebooks/
- [x] T2b Gap check, round 2 (FINDINGS.md). Still PARTLY DONE; claim narrowed
- [x] T5b Make E1 runnable: tested end to end on a toy pair, controls fixed (EXPERIMENTS.md 1.7), Kaggle configs
- [ ] T6a Run `kaggle/topic-a-e1-smoke.json`. Secrets are set; the owner must press Run workflow (the agent's
  GitHub access gets 403 on workflow dispatch)
- [x] T5c GPTQ checked against gptqmodel on synthetic layers (EXPERIMENTS.md 1.7)
- [ ] T6b Run full E1, `kaggle/topic-a-e1.json`, only after the smoke run is clean
- [x] T9 E2 generation harness (`scripts/e2_generate.py`, `notebooks/E2_generation.ipynb`, two configs):
      built and checked on toy data on CPU only. Not run on a GPU, on Kaggle or on real models.
- [ ] T10 Owner decision: E2 cost. Estimated (not measured) 76 T4-hours for seven core variants on one pair;
      a first stage (rl, p, gptq_w3, noise_w3 on MATH-500) is about 28, near the shared ~30 h week.
- [x] T7 Open 2611.38614 (dither lemma): the lemma is prior work; its near-zero failure mode added to E1 (A2)
- [ ] T8 Owner decision before T6b: loosenings L1 (PIVOT), L2 (flip condition), L3 (GPTQ controls), EXPERIMENTS.md 1.7
- [x] T11 Code review and design review of E1; bugs fixed, stricter rules A3 adopted (toy-tested only)

Status 2026-12-23: E1 is ready to run on a free Kaggle T4 (estimate 2-4 h per pair). Nothing has been run on the
real models or on Kaggle. Waiting on the owner for T6a.
