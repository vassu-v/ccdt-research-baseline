# Advisor: one-hour speed test on S2-swap (2026-12-25)

## Verdict: GO, with Shorya's go to push. No code change needed for this run.
## Exact params (`kaggle/topic-b-s2-swap.json`)
- `"budget_hours": 1.0` (was 10.5). Keep `batch_size` 8, `expect_s0`, `stage`, both `resume_from` folders, T4.
- Queue: `kaggle/queue/request.json` = `{"action": "push", "config": "kaggle/topic-b-s2-swap.json"}`.
- Expected cost: 1.05-1.15 session-hours (quota guess: about 9 left).
## Will it generate? Yes, unless something below fails
- The gate passes by bound (66/200 = 0.33 >= 0.15). The budget clock starts before prepare.
- Prepare plus downloads took about 9 min in S1. Arms may start until minute 30, so about 20 min of margin.
- A_onq (87 problems left) starts on GPU 0, A_refit (200) on GPU 1. About 49 min of generation each.
- After minute 30 no further arm starts, so a GPU whose arm ends later than that sits idle.
- Each worker first runs the 4-probe check. If under 3/4 match, the arm dies; the other S1 arms then start and likely
  die too. That costs about 15 min and gives no speed. Read `fastgen check:` in the arm log.
- 0.75 is not advised: arms would have to start by minute 15.

## tok/s and saved traces
- tok/s is printed every 500 steps to `e1_results/logs/A_onq.log` and `A_refit.log`, NOT to the kernel log (which only
  shows the tail of a failed arm). It arrives with the `output` action after the run. S1's pull did include logs.
- It is a running average, per GPU. Use the last line. S1 reference: about 39 tok/s (batch 16).
- Only finished problems are saved; the up to 8 in flight per GPU are lost. Short answers finish first, so do not quote
  partial accuracy. At 40-100 tok/s expect only tens of finished problems per arm.
- Probe traces belong to S1 arms, under S1's fingerprint, so a later edit to fastgen or s2_swap does not discard them.
- A_refit's scales are recomputed each session; GPU sums may differ slightly, so its traces can mix near-identical models.

## Resume and bundle size
- Next session: run `output`, check `results/qr-topic-b-s2-swap/e1_results/` has the jsonl files, then push the same
  config with a new budget. `resume_from` is already right: S1 folder first, S2 folder second (later one wins).
- Bundle measured now: notebook 585,698 bytes. After the probe: about 0.62-0.65 MB (estimate).
- Full run: about 1,600 more rows at about 300 bytes each plus result files: about 1.19 MB. It passes 1 MB (limit
  unverified) at roughly 70% done. Fix before the long sessions, not now: in `kaggle_bundle.resume_files`, skip the
  jsonl of any arm that already has its result json (s2_swap reads jsonl only for unfinished arms). Test that resume.

## Memory (computed, not measured)
- Cache at batch 8: about 115 KB per position per sequence x about 9,000 x 8 = 8.3 GB. Model fp16 about 3.5 GB.
  Total about 12 GB of the T4's roughly 15.8 GB (14.7 GiB): fits. Batch 16 would not. OOM halves the batch.

## Overrun
- Normal path: generation stops within one step of the deadline. Tail (20 s polling, analysis, export) is 1-3 min.
- No timeout covers: a hung download in prepare or in a worker (Qwen weights are fetched by workers), or a hung CUDA
  call. `run_arms` waits forever; only Kaggle's 12 h cap ends it, which would exceed the quota left.
- Guard: check `status` 75-80 min after the push; if still running, Shorya cancels it on kaggle.com. A cancelled run may
  lose outputs (unverified). `kaggle kernels push` may accept `--timeout` (seconds); unverified, workflow not using it.

## fastgen on GPU: what CPU tests cannot show (test_fastgen_cpu and test_s2_cpu pass, transformers 5.27.1)
- Masked one-token SDPA on T4 gets non-contiguous K/V views (stride = capacity). CUDA picks another kernel than CPU: it
  could error, or fall back to the slow math kernel. The self-check catches errors, not slowness; the speed line does.
- Good: in 5.27.1 this path uses `pack_gqa`, so KV heads are not copied with `repeat_kv` at every step.
- fp16, device and mask shape match the original decoder's calls; the check covers prefill and 32 steps only, not
  refill, row removal or window moves (CPU-tested only).

## A smaller probe instead?
No: setup (about 10 min) dominates, a new probe saves no work, and this run measures the production setting.

## Read the result like this
About 1,810 problems were left before the probe (about 8.5M tokens). With two GPUs and about 7.9 h left, finishing all
needs about 150+ tok/s per GPU. Below that, ask which arms to drop before pushing again.

## What changed
- Resume bundles now skip the traces of finished arms (`scripts/kaggle_bundle.py`); restored data is about 170 KB now.
- Run not queued: the owner put GPU runs on hold on 2026-12-25.
- When released: set only `params.budget_hours` to 1.0, check status about 75-80 minutes after the push.
