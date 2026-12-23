# Advisor: S2-swap and E2 smoke (2026-12-23, branch topic-b-efficient-2bit)

Basis: code and config reading; `test_s2_cpu`, `test_e2_run_cpu`, `test_e2_cpu` pass (CPU, tiny models);
a simulation of `factorial_rules`. No S1 log or output seen. Nothing here ran on a GPU.

## Verdicts
| Run | Verdict |
| --- | --- |
| `topic-b-s2-swap` | **NO-GO until B1 is fixed**, then GO if S1 finishes all five needed arms and gap >= 15 points |
| `topic-b-e2-smoke` | GO (apply N1 first; free) |
| `topic-b-e2-smoke-resume` | GO after the smoke log shows finite loss, `tokens` > 0 and the memory probe line |

## Blocker
**B1. S2's 6 h budget is very likely too short, and a cut run gives no factorial.**
- S2 generates 1,400 answers. S1 generates 1,200 and is past about 6 wall hours unfinished.
  So S2 needs at least about 7 h wall at S1's speed, more if S1 is far from done. "3.8 T4-h" is 2x or more low
  (about 14 T4-h if both T4s are billed; unverified).
- `run_arms` starts no arm after `budget_hours - 0.5` = 5.5 h. `factorial_rules` needs all 8 cells complete, so
  losing the late arms (`c0s0g1`, `c1s1g0`, `refit_c1g1`) leaves no attribution until a second session.
- Fix: add `"budget_hours": 10.5` to `params` in `kaggle/topic-b-s2-swap.json` (not part of the fingerprint).
  After S1, set the estimate from its `gen_seconds` (the script prints a projection) and confirm the quota covers it.

## Non-blockers
- **N1. Smoke time budget is tight for the evaluation path.** Deadline is 1.25 h and eval arms start only in the
  first 45 min (`deadline - 1800`). If downloads plus the 30k-row OpenR1 skip are slow, evaluation is silently
  skipped ("not started") and the smoke does not test it. Set `budget_hours: 3.0` in both smoke configs.
- **N2. The smoke does not measure real speed.** `max_new` is 512; the full run goes to 8,192, where a few long
  rows run at small batch. Do not size E2 from smoke tok/s; use S1's logs for long-trace decode speed.
- **N3. E2 full-run estimate (about 6 h) is doubtful.** With decode at half the assumed 400 tok/s, 3.4M rollout
  tokens alone are near 5 h, before training and 500 eval answers. Expect the `e2-s2` second session; re-estimate
  from S1 before asking for quota.
- **N4. `require_resume` passes with `tokens: 0`** (the manifest is written at start). In the resume log check
  for `restored from ... N trained tokens` with N > 0 and `resumed at round`.
- **N5. S2 bundle size.** It inlines S1's generation JSONLs, which S2 never reads, plus S2's own on resume.
  I recall a Kaggle source limit near 1 MB (not verified). Check the bundled notebook size before pushing;
  if near it, skip S1's `*.jsonl` for S2 in `kaggle_bundle.py`.
- **N6. S1 resume note in STATUS / S1_DECISIONS is misleading.** The bundle uses the code embedded in
  `notebooks/S1_public_checkpoints.ipynb`, not `scripts/`. That committed notebook is identical to `b95b171`,
  so push it as is. Restoring `scripts/e1_lib.py` does nothing. **Do not run `build_s1_notebook.py`** before S1 is
  complete: it would change the fingerprint, redo arms, and S2 rejects mixed fingerprints.
- **N7. S2 resume needs the `output` action first**, so `results/qr-topic-b-s2-swap/` exists; otherwise the
  bundler silently restores nothing from it and eight arms start over. Same notebook for both sessions.
- **N8. S2 gains verdict is underpowered.** In simulation with true gains effect zero (n=200, arms sampled
  independently), "negligible" comes out only about half the time, else "undetermined". Do not rerun for it.

## Controls and power (checked)
- Location rule is adequate at a 40-point gap: codes 100% or 80%, 50/50 and co-adapted truths were classified
  correctly in 99% or more of 300 draws. At a 20-point gap, "codes" is found 80-89%, "no attribution" about 10%.
  The simulation assumes a common item correlation of 0.6; it is not evidence about real outcomes.
- OnQ reconstruction: local S0 has 100% of groups on grid, so `A_onq` is not an approximation in weight space.
- `expect_s0` values match `results/s0-local/s0_report.json`.
- E2 start state equals S1's `A_start` construction by code reading; 196 linears, 113 norms and the embedding
  match what `build_student_from_codes` asserts.
- S2 and E2 notebooks match `scripts/` byte for byte (ignoring outer whitespace).

## Not verified
T4 memory at 8,192 tokens (estimated to fit; the probe tests it), Kaggle's mount path and `kernel_sources`
behaviour (the recursive glob and `require_resume` cover the likely cases), OpenR1 streaming time, quota billing.

## What changed
- `budget_hours` set to 10.5 for the swap test and 3.0 for both distillation smoke configs.
- `topic/S1_DECISIONS.md`: resume needs no `e1_lib.py` restore; do not rebuild the S1 notebook (checked: unchanged since b95b171).
- STATUS: the swap test is at least 7 wall hours, not 3.8; quota must be confirmed before queuing it.
- Open: check the bundled notebook size before the swap push; size the full distillation run from S1's logs.
