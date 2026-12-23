# Status: topic B (efficient 2-bit)

Updated 2026-12-23, about 06:55 UTC. Nothing has run on a GPU yet.

## Worked
- Gap check round 2: verdict "partly done", confidence medium-low (`topic/FINDINGS.md` section 5).
- E1 runs end to end on CPU with a tiny random model, including resume. Four Kaggle configs: `kaggle/topic-b-e1-{smoke,core,extra,e1b}.json`.

## Did not work
- arXiv, huggingface.co and GitHub Actions are blocked from this container, so no real weights, no real data, and no way to start or check Kaggle runs from here.
- Three December 2026 papers have only been seen as search excerpts.

## In progress
- Independent review of the E1 code; red-team of the method with a free-GPU plan for E2; survey of runnable baselines.
- E2 training code (`scripts/e2_scale_opd.py`): written, **not yet tested**.

## Next
1. Fix what the review finds, then test the E2 code on CPU.
2. Fold the red-team plan into `topic/EXPERIMENTS.md`.

## Needs Shorya
To run E1 smoke: repo secret `KAGGLE_API_TOKEN`, repo variable `KAGGLE_USERNAME`, then Actions > kaggle > Run workflow
(branch `topic-b-efficient-2bit`, action `push`, config `kaggle/topic-b-e1-smoke.json`). The orchestrator asked for topic A's
smoke test to work first.
