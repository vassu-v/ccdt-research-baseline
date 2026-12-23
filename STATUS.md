# Status (topic A)

Updated 2026-12-23.

## What worked
- E1 code, notebook and Kaggle configs run end to end on a tiny random model pair (`scripts/test_e1_toy.py`).
- **First real-model numbers (weights only, pair P1):** INT4 keeps the RL weight change on average
  (pi 1.01), the same as a shuffled copy of it. No sign of erasure in weight space. Rounding error is
  about 85x the change, so whether behaviour survives is still open (`topic/FINDINGS.md`).
- E2 generation harness built; passes a toy test only.
- Our GPTQ matches `gptqmodel` 7.15.0 on synthetic layers.

## What didn't
- Starting the kaggle workflow from the agent session: GitHub answers 403. No Kaggle run yet.
- No logit-space or accuracy results on real models yet (needs a GPU).

## In progress
- Re-run of the P1 weight analysis (fixes the columns on which weights changed code; retention unchanged).

## Changed after review (before any model-output data)
- Fixed: scoring now averages per trace as planned; a GPTQ seed was being dropped.
- Go/no-go made stricter (A3): null band over random seeds, matched damage, a positive control.
- Cost of the full E1 run is now an estimated 4-6 T4-hours (not measured), up from 2-4.

## Needs Shorya
- Actions > kaggle > Run workflow: branch `topic-a-quant-undoes-rl`, action `push`,
  config `kaggle/topic-a-e1-smoke.json`. Then `status`, then `output`.
- Before the full run, decide three proposed loosenings (`topic/EXPERIMENTS.md` 1.7). Most important, L1:
  as written the "it is just noise" verdict can almost never fire.
- Before E2: decide the cost question (`topic/TASKS.md` T10).
