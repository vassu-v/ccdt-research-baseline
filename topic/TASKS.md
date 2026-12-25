# Tasks (topic A)
- [x] T1 Landscape survey: quantization x reasoning/RL models, delta-aware compression, quantization undoing fine-tuning/unlearning/safety. Output topic/survey/landscape.md
- [x] T2 Gap check: hunt for any paper that measures RL-delta erasure or reversion to the parent under PTQ. Output topic/FINDINGS.md (verdict: open / partly done / done)
- [x] T3 Verify model pairs on Hugging Face (parent -> RL child), sizes, licences. Output topic/MODELS.md
- [x] T4 Experiment plan with kill/go rules and power. Output topic/EXPERIMENTS.md
- [x] T5 Notebook E1 (weights + teacher-forced reversion; Kaggle T4). Output notebooks/
- [x] T2b Gap check, round 2 (FINDINGS.md). Still PARTLY DONE; claim narrowed
- [x] T5b Make E1 runnable: tested end to end on a toy pair, controls fixed (EXPERIMENTS.md 1.7), Kaggle configs
- [x] T6a Smoke run version 3 (float32) passed on a T4, about 31 min. `results/qr-topic-a-e1-smoke/`
- [x] T12 E2 now defaults to float32, as E1 (A5). Its cost estimate (T10) predates this and is likely low
- [x] T13 `scripts/e1_report.py`: writes VERDICT.md from a run's summary
- [x] T14 Replication pair P4 configs (`kaggle/topic-a-e1-p4*.json`, `E1_PAIR`); not run. Configs and tokenizers checked (2026-12-23): P4 parent and child
      share the template; C1 (R1-Distill child) uses its own template, which the parent then sees. Weights not loaded
- [x] T15 `topic/PAPER_SKELETON.md` (subagent draft; result slots are placeholders, claims need a re-check)
- [x] T6b (done 2026-12-23: AMBIGUOUS) Run full E1, `kaggle/topic-a-e1.json`, only after the smoke run is clean
- [x] T9 E2 generation harness (`scripts/e2_generate.py`, `notebooks/E2_generation.ipynb`, two configs):
      built and checked on toy data on CPU only. Not run on a GPU, on Kaggle or on real models.
- [ ] T10 Owner decision: E2 cost. Estimated (not measured) 76 T4-hours for seven core variants on one pair;
      a first stage (rl, p, gptq_w3, noise_w3 on MATH-500) is about 28, near the shared ~30 h week.
- [x] T7 Open 2611.38614 (dither lemma): the lemma is prior work; its near-zero failure mode added to E1 (A2)
- [x] T8 Owner adopted L1 (PIVOT rule, A4). L2 and L3 not adopted; the current GO rule stands
- [x] T11 Code review and design review of E1; bugs fixed, stricter rules A3 adopted (toy-tested only)

Status 2026-12-23: E1 is ready to run on a free Kaggle T4 (estimate 2-4 h per pair). Nothing has been run on the
real models or on Kaggle. Waiting on the owner for T6a.
- [ ] T16 Trace-calibrated GPTQ arm (A6): coded and toy-tested; add-on run `kaggle/topic-a-e1-gptqt.json` after full E1.
      Resume tested on the toy pair against the running code (75b200d): earlier variants and verdict unchanged
- [x] T17 `scripts/e1_report.py` also draws the main E1 figure (VERDICT.png)
- [x] T18 (resolved by A7: P4, limit stated) Replication pair: P4's stored update is mostly bfloat16 rounding (FINDINGS). Before queuing P4, look for an RL pair
      stored in float32, or state this limit with the P4 result. Candidate: P2 (MODELS.md: parent and child stored float32)
- [ ] T19 Before any E2 GPU shard: one full-length batch test (batch 8) and a new cost; run `rl,p` first and go on only if
      the parent-to-RL accuracy gap excludes 0; noise control damage-matched per E2-A1 (approved by Shorya 2026-12-23)
- [ ] T20 Owner decision: how to resolve the ambiguous GPTQ arm (more dithered-GPTQ seeds needs a written plan change)
- [ ] T21 E2 throughput: pick an option in `topic/E2_GATE_PLAN.md` (owner); nothing on Kaggle until the owner says go
