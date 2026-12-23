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
- Full E1 run on Kaggle (pair P1), queued 13:05 UTC, still running at 18:26 UTC (5 h 20 min). Estimated 4.5-8 h.
- Rule L1 adopted by the owner: a clean noise result now counts as a verdict (PIVOT). GO rule unchanged.

## Ready, not queued
- E1 add-on: GPTQ calibrated on the model's own traces (report-only), after E1 completes.
- Replication on P4 (fixed in advance), only after P1 gives GO or PIVOT. P4's stored update is mostly bfloat16
  rounding, so it is a weak replication.
- E2 rule changed before any E2 data (approved by the owner): noise scaled to GPTQ's damage, paired test, and a
  noise control on the parent; "specific" needs the RL model to be hit harder than its parent.

## Changed after review (before any model-output data)
- Fixed: scoring now averages per trace as planned; a GPTQ seed was being dropped.
- Go/no-go made stricter (A3): null band over random seeds, matched damage, a positive control.
- Cost of the full E1 run is now an estimated 4-6 T4-hours (not measured), up from 2-4.

## Kaggle GPU time (topic A, 2026-12-23, from kernel logs and clocks, not from Kaggle's quota page)
- Smoke v1 about 2 min, v2 29 min, v3 31 min: about 1 h.
- Full E1 (pushed 13:05 UTC): at most 5 h 20 min by 18:26; projected total 5.5-8 h (estimate).
- So topic A today: about 5.5-9 h of the shared ~30 h week. A possible add-on (trace-calibrated GPTQ,
  1-1.5 h estimated) is not queued.

## Needs Shorya
- Before E2: decide its cost (`topic/TASKS.md` T10). With the added parent control it is eight variants, about
  87 T4-hours by scaling the old estimate (not measured; float32 probably adds more). That is about three weeks of
  the whole shared quota. The first gate (`rl,p` only) alone is about 22 T4-hours.
