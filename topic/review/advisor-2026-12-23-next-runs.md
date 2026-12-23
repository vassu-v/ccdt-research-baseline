# Advisor review: next GPU runs (2026-12-23)

Read-only review of the code at HEAD. No runs, no edits besides this file. The running full E1 job was not touched.
NB = `notebooks/E1_reversion_diagnostic.ipynb` (line numbers of the .ipynb file). E1 = `scripts/e1_reversion.py`,
E2 = `scripts/e2_generate.py`.

## Blocking

**B1. The add-on can silently become a second full E1 run.** (`NB:117-122`, `E1:336`, `kaggle/topic-a-e1-gptqt.json:15-16`)
If the kernel source is not mounted (full run unfinished or failed, wrong slug or path), the glob matches nothing,
`check_resume` returns because there is no `config.json`, and everything is recomputed: 4.5-8 h instead of 1-1.5 h.
- Fix: after the copy, when `E1_EXTRA` is set, raise unless `config.json`, `traces.jsonl`, `function_summary.json`,
  `tf/RL.pt`, `tf/P.pt` and every non-`_inj` P record and every RL record of the base variant plan exist.
- Queue only after the full run's status is "complete". Save its `function_summary.json` first; after the add-on,
  check that the `gptq_w3` and `rtn_w3` readouts are identical.

**B2. Fix the replication pair now, in writing, before any P1 function-level number is read.**
(`topic/EXPERIMENTS.md:156`, `topic/TASKS.md:29`, `topic/MODELS.md:18`) T5 allows "P4 or P2". Choosing later, or
trying the second after the first fails, is a free second chance at replication. This narrows a rule, it does not loosen it.
- P2 is not independent of P1: its parent is P1's child (`MODELS.md:18`).
- P2 is length RL. The L1 paper (2503.04697, opened through HF papers) appends "Think for N tokens." to each prompt
  at training and inference. Our suffix has no such line, so L1 would be measured off its training distribution.
- **P2 cannot be run today:** `NB:79-80` handles only P4 and C1, so `E1_PAIR=P2` silently runs P1 under P1's name.
- Recommendation: P4 as the replication (different base model, independent RL run), with the limit stated: the released
  update is largely shaped by bf16 rounding (`FINDINGS.md:284`). It still tests the released model, but a failure on
  P4 will be hard to interpret. Keep P2 as a separately labelled length-RL extension. L1-Exact and DeepScaleR configs
  both say float32 (checked on the Hub); its delta has not been checked, so run the free CPU weight-level part first.
- Either way, make `NB` raise on an unknown `E1_PAIR`.

**B3. E2 will run out of memory on a T4.** (`E2:83`, `E2:94`, `E2:82`, `E2:228`; `E2_generation.ipynb:64`)
Computed, not measured: weights in float32 are about 7.1 GB. The KV cache is 28 layers x 2 (k,v) x 256 values x 4 B
= 57 KB per token per sequence; at batch 32 that is 7.3 GB at 4,000 tokens and 15 GB at 8,192. The 16 GB card
overflows near 4,500 tokens, which nearly every batch of 32 will reach. The smoke run stops at 1,024 new tokens
(`E2_generation.ipynb`, config cell), so it cannot see this. Resume would retry the same batch and fail again.
- Fix before shard 1: `E2_BATCH_SIZE=8` (about 11 GB at full length). `batch_size` is a run field, so it cannot
  change later. Make the smoke run do one batch forced to 8,192 tokens (set `min_new_tokens` in the smoke only).
- Then re-estimate cost from that batch. The 76 / 28 T4-h figures (`TASKS.md:18-19`) predate float32. The header
  still says fp16 (`E2:3`). Smaller batches lower throughput; one shard may use up to 11 h of the 30 h week.

**B4. E2's noise comparison can label a real effect "noise". Settle before the `gptq_w3` / noise shard.**
(`EXPERIMENTS.md:207-209`, `E2:588-595`) `rl_noise_w3` has RTN's error size, not GPTQ's, uses one seed, and no
dithered-GPTQ null exists in E2 (A3 found this necessary in E1). The code fires "is noise" when B_gptq lies inside the
noise run's interval, ignoring the paired `B_minus_noise` it computes. With a small P-RL gap, B is very wide or undefined.
- Fix: run shard 1 (`rl,p`) alone, and go on only if the P-RL accuracy gap's interval excludes 0.
- No E2 data exists, so the owner can still decide now to (a) decide on paired `B_minus_noise`, with "inconclusive"
  as a third outcome, and (b) require matched damage or call the noise arm a descriptive control.

## Decision rules (EXPERIMENTS.md 1.5 and 1.7): can they give a wrong verdict?

Yes, in the ways below. No rule change is proposed; handle these in reporting. No function-level P1 result exists yet.
- **Wrong PIVOT, small erasure.** PIVOT only needs S inside a t-band (`E1:1047`, K=5 for GPTQ, about +/-3 sd). The
  positive control shows that 25% removal is detectable, not 10-20%. Report "no erasure of about 25% or more
  detected", with S / null mean and its interval, never "no erasure".
- **Wrong PIVOT, offset null.** The primary is deterministic, the null dithered; under no erasure their S need not
  agree. If deterministic S sits above the null by some amount, erasure of that size lands back inside the band.
  Report S_inj / S_primary (expected near 0.75) as a check on the control (`E1:1076-1079`).
- **Wrong GO, not RL-specific.** The nulls ask "does this quantizer shrink the delta more than a dithered one", not
  "more than it would shrink any delta of this size". Generic rounding effects (near-zero cell, bf16 lattice) could
  give GO. Word GO accordingly, or pre-declare now a report-only permuted-delta arm at function level.
- **GPTQ band too narrow.** `gptqd` seeds all use calibration seed 0 (`E1:1308`); the primary averages three draws.
  Calibration variance is not in the band. Report the three per-seed S values.
- **GPTQ GO is hard to reach (false AMBIGUOUS).** A1 compares GPTQ-W3 with `noise_w3` and RTN `dither_w3`
  (`E1:1088-1089`), which likely do more damage, so "rho above noise by 0.05" may be out of reach. Report
  `damage_matched`. In practice RTN-W3 may carry any GO.
- Minor: the joint GO (`E1:1135`) does not check that the second primary's null is matched or unsaturated. State it if
  it matters in the result.

## Non-blocking

1. **Disk, add-on:** fine by estimate. 526 B/token/record, at most 262k tokens: 138 MB per record, 84 base records,
   about 12.5 GB at the cap including ids and the two new records. Under 20 GB. Add a free-space check before copying.
2. **Retrieval:** `kaggle.yml:104-106` downloads every output, then deletes files over 50 MB. About 12 GB on a GitHub
   runner is close to its free disk. Fix: download only summaries (file filter, if the CLI version has one) or `df` first.
3. **Earlier results are not overwritten:** the add-on has its own slug and results folder. Inside its copy,
   `config.json`, summaries and figures are rewritten; keep the original output (B1).
4. **Code drift:** hash `a75b2a4e4b39` matches commit 75b200d. The diff to HEAD changes weight-summary pooling and adds
   `gptqt`, not function-level metrics. `pip install` is unpinned: record torch/transformers and compare with the full run.
5. **`gptqt_w3` reading:** it has no null of its own (other calibration, other damage). Do not compare it with the
   `gptqd` band. `E1:1234` relies on `_name_or_path` equalling the repo id; true for P1, keep in mind for other pairs.
6. **Revisions:** `NB:55` leaves them unpinned. For P4 set the hashes in `E2:46` (P4 branch only, so the add-on's
   resume is unaffected). For the add-on, a moved Hub `main` makes `check_resume` stop: pin to the full run's hashes.
7. **P4 order:** run `topic-a-e1-p4-smoke` first. Its INT8 gate could fail on such a small delta; that means stop, not
   adjust. Cost is another 4.5-8 h (P1's estimate, not measured).
8. **E2 sharding:** `e2.json:17` has empty `kernel_sources`. Pull shard 1's output before pushing shard 2 under the
   same slug, or give each shard its own slug. Self-attachment is untested. `metrics` needs all shards in one folder.
9. **E2 on P4/C1:** 8,192 new tokens exceeds their 4K context; cap per pair before those shards.
10. **The N=128 fallback (`EXPERIMENTS.md:102`) does not fit as written:** `n_traces` forces a fresh run, records
    would be about 23 GB (over 20 GB), and time would about double. Plan a sharded version before it is needed.
11. **Budget order:** today 5.5-9 h used (`STATUS.md`), add-on 1-1.5 h, P4 4.5-8 h. Do not start an E2 shard until the
    P1 verdict is in and B3 is fixed.

## What we changed (orchestrator)
1. Add-on: the notebook now stops if `E1_EXTRA` is set and the earlier records are missing. Queue only after E1 completes.
2. Replication pair fixed as P4 before any P1 function-level number was seen (EXPERIMENTS A7); unknown `E1_PAIR` now stops.
3. E2: notebook default batch size 32 -> 8. Still to do before any E2 shard: one full-length batch test and a new cost.
4. E2 gate (run `rl,p` alone first, continue only if the parent-to-RL accuracy gap excludes 0): recorded in TASKS;
   any change to E2's decision rule is Shorya's call and must come before E2 data.
The rule limits are recorded in A7 as reporting safeguards; no rule was changed.
