# E2 and S2-swap code review (correctness bugs only)

2026-12-23. Scope: `scripts/e2_scale_opd.py`, `e2_run.py`, `e2_full.py`, `s2_swap.py` and what they use from
`s1_run.py`, against section 2 of `method_redteam_and_e2_plan.md` and "S2-swap" in `EXPERIMENTS.md`.
CPU only, tiny models or synthetic result files. No code was changed. The repo's test files were not rerun.

## Findings, most severe first

### 1. High (if S1's gap is 15-30): the planned 500-problem E2 eval loses rho and the gates
- Plan: with `A_OnQ - A_init` at 15-30 points, use 500 problems for S2's final evals.
- `e2_run.s1_results` (l.371) keeps S1 files only if `math_n` equals E2's. S1 ran 200, so E2 at `math_n=500`
  drops all of them: no rho, no scale-only verdict, and FULL reports `incomplete` unless the equal-budget kill fires.
- Reproduced: `s1_results` returns `{}` for `math_n=500` against S1 files at 200.
- Also: nothing in E2 reads S1's validity verdict. The 500 switch and the under-15 stop are manual.

### 2. High (on the extension path): the "+50% tokens, then final" rule is not implemented
- The verdict says to raise `train_tokens` x1.5 and resume. `on_half.pt` is written only if absent
  (`e2_run.py` l.305), so it stays at the old half point.
- `half_to_full` then spans far more than half the budget, which biases "flat curve" towards "still rising".
- Nothing records that an extension happened, so the verdict can ask for another one instead of being final.
- Reproduced: `train_tokens` 150 then 450 gives 497 trained tokens with `on_half` still at 128 (should be about 225).

### 3. Medium (resume): FULL can stay "unfinished" forever
- `save()` in `e2_full.train_loop` writes `full_resume.pt`, then `full.pt`, history, and the manifest last.
- If the process dies in between on the final save, the resumed history is already at target: the loop is skipped,
  `step == saved`, and the manifest is never updated. `main` then prints "start another session" every time and
  never evaluates. ON catches this up (`if hist: record(hist)`); FULL does not.
- Reproduced: manifest reset after a finished save, two resumes: history 43 tokens, manifest 0, target 43.

### 4. Medium (resume): `save_atomic` is not atomic
- `e2_full.py` l.296-298 deletes the old file, then `shutil.move`s from `/tmp` into `out_dir`. Across filesystems
  that is a plain copy (I did not check Kaggle's mounts). A kill during the 11 GB copy leaves a truncated
  `full_resume.pt` and no earlier one; the next session would fail to load it.
- Reproduced with a forced cross-device rename and an interrupted copy: `torch.load` raises `RuntimeError`.

### 5. Low: gate boundaries depend on float rounding
- `rho < 0.3` has no tolerance (`e2_run.py` l.398, `e2_full.py` l.643), unlike `rho >= 0.5 - eps`. Some exact-0.3
  results kill: start 40, ON 58, OnQ 100 of 200 gives 0.29999999999999993 (436 of 1920 exact cases tried).
- `s2_swap.main` l.352: a gap of exactly 15 points can fail the run condition (0.60 - 0.45 < 0.15, so no arm runs).

### 6. Low (silent mixing; by reading, not reproduced)
- `s1_results` checks neither `start_id`/`onq_id` nor that the three S1 files share a fingerprint (S2 checks both).
- `s2_swap.main` and `s1_run.main` lack E2's `answers_match` self-test. If `math-verify` fails in one session only,
  cells scored by different checkers are compared without warning.

## Checked by reading, no bug found
- Loss: response-token positions, union top-k with residual bucket, chunked head backward, loss scaling.
- Gradients and optimizer: STE mask, theta gradient, latent Adam with bf16 moments, 2-bit pack/unpack.
- Refit normal equations, Shapley weights, interaction term, problem pairing, S2 location and refit rules.
- ON and FULL share prompt order, rollout seeds and shuffles; the LR-sweep split is reproduced.
- FULL stops at the first round end past ON's token count, so it may train up to one round more.

## What changed

2026-12-23. All six fixed; no threshold changed. CPU only. Each has a regression test in `scripts/tests`
(tests of e1, s1, e2, e2_run, e2_full and s2 pass). Affected notebooks rebuilt. No GPU run.

1. `e2_run.s1_gate`, run by ON and FULL before the fingerprint, reads S1's gap: under 15 points stops; 15-30 sets
   `math_n` to 500; 30 or more keeps 200. In the 500 case the ON session also runs `A_start`, `A_onq` and `A_refit`
   on the 500 problems (`e2_results/s1/`, S1's own code), and FULL refuses to start without them. If S1 is not
   attached, it only warns. Test: `test_s1_checks`, and an end-to-end run in `test_e2_run_cpu.py`.
2. The manifest records the budget and whether it was extended. Once the half checkpoint exists, the only change
   allowed is one +50% of a finished budget; a snapshot kept at 3/4 of the old budget becomes `on_half.pt`.
   After the extension the extension verdict cannot recur. FULL reads the flag from ON, so run the extension before
   FULL. `topic-b-e2-smoke-resume.json`: `train_tokens` 16000 -> 12000, since a doubling is now refused.
3. `e2_full.train_loop` saves again when the manifest is behind the history.
4. `save_atomic` writes beside the old file and renames. Two 11 GB copies would not fit in the output limit the old
   code cites (20 GB), so the latents' Adam moments are now a second file, `full_moments.pt` (peak about 18 GB,
   estimated, not measured). Limit: a kill between the two writes resumes with moments one save older (logged);
   a kill during the first save restarts them at zero.
5. Tolerance 1e-9 on the rho < 0.3 and flat-curve tests, S2-swap's 15-point run condition and its other gates.
6. `s1_results` requires matching `start_id` and `onq_id` and one S1 fingerprint. `s2_swap.main` now runs the
   `answers_match` self-test. **Not fixed:** `s1_run.main` still lacks it (file frozen while S1 is in flight).

One reading to confirm: if rho < 0.3 and the curve is still rising after the extension, the verdict is GRAY, not
KILL. The KILL rule requires a flat curve, and section 2 says anything else is GRAY.
