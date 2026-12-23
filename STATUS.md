# Status (topic A)

Updated 2026-12-23.

## What worked
- Kaggle smoke run in float32 ran end to end on a T4 (about 31 min) and passed every sanity check
  (4 short traces, so its numbers are not results).
- E1 code, notebook and Kaggle configs run end to end on a tiny random model pair (`scripts/test_e1_toy.py`).
- **First real-model numbers (weights only, pair P1):** INT4 keeps the RL weight change on average
  (pi 1.01), the same as a shuffled copy of it. No sign of erasure in weight space. Rounding error is
  about 85x the change, so whether behaviour survives is still open. Of the few weights that change
  grid level, 96% move the right way (`topic/FINDINGS.md`).
- E2 generation harness built; passes a toy test only.
- Our GPTQ matches `gptqmodel` 7.15.0 on synthetic layers.

## What didn't
- Kaggle: the first queued smoke run failed on an empty `KAGGLE_USERNAME` variable; fixed by the owner.
- No logit-space or accuracy results on real models yet (needs a GPU).

## Running
- Full E1 run on Kaggle (pair P1), queued after smoke version 3 passed. Estimated 4.5-8 h, extrapolated
  from the smoke log, not measured.
- Rule L1 adopted by the owner: a clean noise result now counts as a verdict (PIVOT). GO rule unchanged.

## Changed after review (before any model-output data)
- Fixed: scoring now averages per trace as planned; a GPTQ seed was being dropped.
- Go/no-go made stricter (A3): null band over random seeds, matched damage, a positive control.
- Cost of the full E1 run is now an estimated 4-6 T4-hours (not measured), up from 2-4.

## Kaggle GPU time (topic A, 2026-12-23, from kernel logs and clocks, not from Kaggle's quota page)
- Smoke v1 about 2 min, v2 29 min, v3 31 min: about 1 h.
- Full E1 (pushed 13:05 UTC): at most 1 h 50 min by 14:55; projected total 4.5-8 h (estimate).
- So topic A today: about 5.5-9 h of the shared ~30 h week. A possible add-on (trace-calibrated GPTQ,
  1-1.5 h estimated) is not queued.

## Needs Shorya
- Before E2: decide the cost question (`topic/TASKS.md` T10).
