# Status: topic B (efficient 2-bit)

Updated 2026-12-23, about 09:30 UTC. **No GPU results yet.**

## Worked
- Gap check round 2: "partly done", confidence medium-low (`topic/FINDINGS.md` section 5).
- E1 (four Kaggle stages) and S0/S1 (no training, public checkpoints) run end to end on CPU with a tiny random model, including resume.
- Code review of E1 found five high-severity problems; all high and medium findings are fixed (`topic/reviews/e1_code_review.md`).
- Baseline survey (`topic/survey/baselines.md`): public 2-bit Qwen3 checkpoints exist to evaluate.

## Did not work / bad news
- Red team: the hypothesis (rotated scalar start + scales-only recovery) is judged more likely to fail than pass. A close published test failed (2610.28537, App. A.7).
- ThinkBit lists on-policy distillation after quantization as future work and already trains scales and norms offline (scoop risk).
- ThinkBit figures in our docs did not match the paper mirror; corrected.
- arXiv, huggingface.co downloads and GitHub Actions are blocked from this container: no real weights, no Kaggle runs from here.
- Three December 2026 papers seen only as search excerpts. The code reviewer was cut off by a usage limit after writing its report.

## Next
1. Run S1 (about 3 T4-h, estimate): it shows whether the public checkpoints behave and where the recovery sits (codes or scales).
2. Run E1 smoke, then core.
3. Only then write the E2 training code. The draft `scripts/e2_scale_opd.py` is untested and crashes on first call.

## S1 first session (ended 2026-12-23 about 22:25 UTC, about 10.5 h after submission)
| Arm | Problems | Result |
| --- | --- | --- |
| Full precision | 200 | 80.0% |
| Calibrated 2-bit start | 200 | 0.0% strict (98.5% of answers loop); 33.5% with a forced answer |
| Rotated GPTQ 2-bit | 200 | 7.0% (+7.0 points over the start, 95% CI 3.5 to 10.5) |
| Recovered (OnQ) | 113 of 200 | unfinished; partial figure is biased upward, not quoted |
| Swap: recovered scales | 74 of 100 | unfinished |
| Refit / swap: recovered codes | 0 | refit crashed (GPU linear solve); codes swap not started |

- **Gate passed by bound:** at least 33 points (66 correct of 113 done, against 0 of 200). No resume now.
- **Both fixes are written and CPU-tested, never run on a T4:** `scripts/fastgen.py` (preallocated cache, token-identical
  on tiny models) and a CPU refit solve. `scripts/s2_swap.py` now also finishes S1's missing arms. 1,813 problems are
  left: about 30 wall hours at S1's speed, 12 at 100 tok/s, 6 at 200. Speed on a T4 is unknown.
- Order now: speed up decoding and fix the refit solve (done), then one GPU session for the rest of S1 plus the swaps.
  Distillation is held: forced answers suggest the main effect is failure to terminate.
- Decoding was far slower than planned (about 40 tok/s per GPU on long answers, against 400 assumed): the key-value
  cache is copied at every token. This must be fixed before any further generation-heavy run, the swap test and
  distillation included.
- The refit crash (`cudaErrorNoKernelImageForDevice` in `torch.linalg.solve`) also affects `scripts/s2_swap.py`.

## While S1 runs (no GPU used)
- **S0 done on CPU** (`results/s0-local/`): 7.1% of codes differ, scales differ by 5.1% (median), zero points are
  identical, norm gains differ slightly. Rescaling the start codes explains only 5.4% of the weight change.
- **E2 ready to smoke-test** (`scripts/e2_run.py`, `notebooks/E2_scale_opd.ipynb`, `kaggle/topic-b-e2*.json`): scales +
  gains only, resume through attached kernel output. CPU tests pass; never run on a GPU. Estimate about 6 h wall on
  T4 x2 (12 T4-h if quota counts both), so it needs a quota decision.
- **Full-parameter arm built** (`scripts/e2_full.py`, `kaggle/topic-b-e2-full*.json`): needs a finished scales-only run;
  CPU tests pass, never on a GPU; about 5.5-6.5 h wall more (11-13 T4-h if both count). Its checkpoint is about 11 GB,
  so never use the `output` action on an unfinished full-arm session. Fixed a likely out-of-memory bug in the
  held-out loss of the shared code.
- **Swap diagnostic ready** (`scripts/s2_swap.py`, `kaggle/topic-b-s2-swap.json`; advisor estimate at least 7 wall hours given S1's speed, not the
  3.8 first planned, so check the quota before queuing), rules
  written before any S1 result; needs S1 outputs in `results/qr-topic-b-s1/`.
- **Novelty** (`topic/survey/closest_two.md`): the "which stored part carries recovery" diagnostic is partly done;
  the swap test looks open
  (short search). PDFs since read: ThinkBit Table 8 already settles scales vs gains; the scalar negative test in
  Beyond 4 Bits is in v1 only.

## Caution
`scripts/e1_lib.py` changed after S1 was bundled. If S1 is cut and must resume, bundle it from commit `b95b171`,
or finished arms are redone.

## GPU order after S1 (weekly free quota shared with topic A, usually about 30 h; remaining not readable from here)
Topic A: about 3.3 T4-h used by about 14:50 UTC, full E1 projected 4.5-8 h (as reported by the coordinating session).
If S1's gap passes: swap diagnostic, then E2 smoke and resume smoke; E2's full run only if what is left after topic A
clearly covers it, otherwise ask. If S1 fails: fallback study inside the leftover quota.

## Plan approved 2026-12-25 (relayed from the owner)
This week's remaining Kaggle time goes to topic B (quota not known; about 9 h is a guess, stay well under it).
1. Advisor check, then a short decoder speed test on the T4 (about 1 session-hour), then re-estimate the hours.
2. Idea: a small RL round after 2-bit quantization. Prior work and GPU cost first; no GPU run without the owner's yes.

- **Released 2026-12-25 12:00 UTC (owner's go). Speed test queued.** Advisor said go (`topic/reviews/advisor_2026-12-25_speed_test.md`), about 1.1 session-hours.
- RL idea (`topic/survey/rl_after_quant.md`): partly done. RL recovering 2-bit reasoning exists; the narrow version
  (frozen 2-bit codes, only LoRA or scales and norms, termination reward) was not found (low-medium confidence). Its
  cheapest test generates about 4.4M tokens: about 16 GPU hours of generation at 75 tok/s, so decoder speed decides it.

## Needs Shorya
Nothing right now. The exact Kaggle hours left would still help.

## Swap run v2 (2026-12-25, `results/qr-topic-b-s2-swap/`)
Partial, one seed; counts are S1 traces plus this run's, merged by problem id.
- Decoder speed: 149 tok/s per GPU (fastgen, batch 8, T4 x2), about 3.7x S1's rate. Its greedy self-check matched 4/4.
- A_onq 198/200 done, 115 correct (final 115 to 117 of 200, so OnQ minus the calibrated start is at least 57.5 points).
- A_refit (closed-form scale refit on the start's codes) 183/200 done, 0 correct, 0 finished (final at most 17 of 200).
- A_swap_scales 74/100 done, 0 correct, 0 finished. A_swap_codes not started.
- v1 hung in setup on a dataset stream and could not be stopped; setup now has time limits.

## S1 complete; first swap cells (2026-12-25 18:45 UTC)
- S1 arms: FP16 160/200, start 0/200, rotated GPTQ 14/200, OnQ 115/200, refit 0/200, scales swap 0/100.
- Codes swap (OnQ codes, start scales and gains): 37/92 (OnQ 53 on the same problems). OnQ codes + refit scales:
  11/93 (OnQ 52). Both unfinished, one seed.
- **This challenges the plan:** recovery training on scales and norms only may not be enough, since the recovered
  scales and gains alone restore nothing. Do not start scales-only training without revisiting this.
- No more GPU runs before the quota reset at 00:00 UTC.

## Swap factorial complete (2026-12-26 07:10 UTC), all cells n=200
- Codes+scales from OnQ: 57.5% (= full OnQ). Codes only: 40.5%. Refit scales on OnQ codes: 12.5%.
  Scales and/or gains without OnQ codes: 0%.
- Shapley: codes 0.85 (CI 0.80-0.91), scales 0.15, gains 0.00. Pre-registered verdict: swaps say codes, refit
  disagrees; report both, no location claim.
- Next (not started): boundary-code swap arms in `topic/METHOD_REVISION.md`; needs new code and an advisor GO.
