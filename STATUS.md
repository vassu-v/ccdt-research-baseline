# Status (topic A)

Updated 2026-12-23.

## What worked
- E1 code, notebook and Kaggle configs run end to end on a tiny random model pair (`scripts/test_e1_toy.py`).
- The kaggle workflow steps pass with a stand-in `kaggle` command.
- Our GPTQ matches `gptqmodel` 7.15.0 on synthetic layers.

## What didn't
- Starting the kaggle workflow from the agent session: GitHub answers 403. No Kaggle run yet.
- No results on real models yet.

## In progress
- Weight-level E1 on the real P1 pair, on CPU.
- Parallel jobs: E1 code review, E1 design red-team, prior-art round 3, E2 harness.

## Needs Shorya
- Actions > kaggle > Run workflow: branch `topic-a-quant-undoes-rl`, action `push`,
  config `kaggle/topic-a-e1-smoke.json`. Then `status`, then `output`.
- Decide the PIVOT rule question (`topic/EXPERIMENTS.md` 1.7) before the full run.
