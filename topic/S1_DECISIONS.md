# S1: why it is slow, and what to run for each outcome
Written 2026-12-23 16:55 UTC, before any S1 output was seen.

## Running time (from reading the code, not measured)
- S1 generates 1,200 answers: 200 problems on five arms plus 100 on each of two swaps, up to 8,192 tokens each.
- The 2-hour wall estimate assumed 400 tok/s per T4 and 3.5k tokens per answer. Both are probably optimistic: weak
  arms often run to the token cap, and Hugging Face's cache is copied at every decode step, so long traces slow down.
  At 200-250 tok/s and 5k tokens it is 3.5-4 wall hours of generation, plus setup, refit and forced answers.
  So 5-6 hours is plausible and this is most likely slowness, not a hang. The log will settle it (`logs/*.log`
  print tok/s every 500 steps).
- At 10 hours the runner stops by itself: no new arm starts in the last 30 minutes, finished answers are on disk.
  A resumed session redoes only what is missing (plus unterminated A_start traces if their text is needed), so it
  should fit. Arm order puts the gate arms first: fp16, start, OnQ, rotation, refit, then the two swaps.
- Resume: push the same config again. The committed S1 notebook embeds the scripts as they were when S1 was first
  queued, so the fingerprint is unchanged. **Do not run `scripts/build_s1_notebook.py` before S1 is finished.**

## After S1 (gate values are in `e1_results/decision.json`)
| Outcome | Next |
| --- | --- |
| Gate arms (start, OnQ) unfinished | Resume S1. Nothing else |
| OnQ minus start >= 30 points | Swap diagnostic (`kaggle/topic-b-s2-swap.json`), then distillation smoke and resume smoke |
| 15 to 30 points | Same, but use 500 problems before any training claim (needs a config change first) |
| Under 15 points | No GPU. Compare our protocol with OnQ's (top-p 1.0, top-k 20, 32k cap) and the loaded weights |
| Forced answer closes half the gap or more | Report termination as the main story; keep the swap, hold training |
| Rotation arm at least start - 5 points | Keep the rotated-start claim for a later stage |
| Rotation arm below start - 15 points | Drop the rotated start |
| Rotation arm between those | Keep it only as a secondary arm (plan section 2) |

## Quota
Kaggle's remaining hours cannot be read from here. Count S1's wall time once it ends (twice that if both T4s are
billed; unverified). The distillation full run (about 6 h wall) and the full-parameter arm (about 6 h) probably do not
both fit this week beside topic A; queue the full run only if the leftover clearly covers it, otherwise ask.

## Commands
`kaggle/queue/request.json`: `{"action": "push", "config": "kaggle/topic-b-s2-swap.json", "note": "<UTC time>"}`,
after `results/qr-topic-b-s1/` is pulled. Smoke: `kaggle/topic-b-e2-smoke.json`, then `...-smoke-resume.json`.

## Outcome, 2026-12-23 (written after seeing S1's partial results)
- **Gate: passed, by bound.** OnQ has 66 correct of 113; the start has 0 of 200. Even if all 87 remaining fail, the gap
  is at least 33 points (>= 30).
- **Deviation from the table above:** "gate arms unfinished -> resume S1" is not followed now; the resume would only
  give the point estimate. It will be finished together with refit and swaps once decoding is fast.
- **Termination:** forced answers score 33.5%, at least half the gap unless the recovered arm ends above 67%. Per the
  table: termination is the main story, keep the swap, hold training.
