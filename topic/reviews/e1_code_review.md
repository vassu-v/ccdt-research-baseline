# E1 code review (before any GPU run), 2026-12-23

Scope: `scripts/e1_lib.py`, `e1_run.py`, `build_e1_notebook.py`, `kaggle_bundle.py`, `kaggle/topic-b-e1-*.json`,
`.github/workflows/kaggle.yml`, against `topic/EXPERIMENTS.md`. No GPU was used and nothing was run on Kaggle.
"Verified" means a CPU script reproduced the behaviour. No code was changed.

## Summary

- The core math (rotation, Hessian rotation, GPTQ) looks right, and the CPU tests pass on transformers
  4.51.3, 4.53.3, 4.57.6, 5.0.0, 5.8.1 and 5.27.1. The notebook matches the scripts.
- Fix 1-4 before the first GPU run. Fix 5 before `e1b`. Item 6 is worth doing before `core`.

| # | Severity | Finding |
|---|---|---|
| 1 | High | Half-finished arms are lost between Kaggle sessions |
| 2 | High | Old results are silently reused after a code or protocol change |
| 3 | High | The `output` action can leave stale result files in the repo |
| 4 | High | A2 runs without act-order, unlike the pre-registered baseline |
| 5 | High (E1b) | Termination mask and pinning are broken in three ways |
| 6 | Medium | Decode path moves about 5x more memory than needed on transformers 4.51-5.8 |
| 7 | Medium | Time budget and arm order can lose the key arm or overrun 12 h |
| 8 | Medium | A failed arm fails the whole notebook |
| 9 | Medium | Boxed answers inside unfinished thinking count as correct |
| 10 | Medium | The GO rule has about 50% power at a true +10 points |
| 11-15 | Low | Prefill OOM, smoke projection, float boundary, cross-session KL, weak guards |

## High

### 1. Partial generations are not restored on Kaggle
- Where: `scripts/kaggle_bundle.py:61-63`; claim in `scripts/e1_run.py:9-10`; `e1_run.py:236`.
- Failure: the bundle embeds only `*.json`, so `<arm>_generations.jsonl` is never restored. An arm cut by the
  deadline (not finalised, exit code 0) is regenerated from zero next session, after being re-quantized. Hours lost.
  `data/` and `e1b_pins.json` (lower-case `e1b`, fails `startswith("E1b")`) are not restored either.
- Fix: also embed the jsonl with the `text` field removed (the other fields are all `analyse` needs, and it stays
  small), keeping the full text in the repo; or attach the earlier output as a Kaggle input and copy it in.
- Verified: yes. A bundle built from a folder holding a jsonl, `data/` and pins embedded only `A0_fp16.json`.

### 2. Stale results are reused without any check
- Where: `e1_run.py:177-179` and `:263`; `kaggle/topic-b-e1-smoke.json:9-11` (same pattern in core/extra/e1b).
- Failure: a result is keyed by arm name only. After fixing a bug and re-pushing `smoke` or `core`, restored arms are
  skipped: smoke "passes" without running the new code, and `decision.json` can mix old and new arms.
- Fix: store a hash of `e1_lib.py` + `e1_run.py` plus the protocol in every result and jsonl record; skip only on a
  match. Remove `resume_from` from the smoke config.
- Verified: yes. `run_arms` started no worker for restored results with a deliberately wrong protocol.

### 3. `kaggle kernels output` does not overwrite existing files
- Where: `.github/workflows/kaggle.yml:73`.
- Failure: the runner checks the old results out first, so their mtime is newer than the Kaggle file. CLI 2.2.6
  (`download_needed`) then downloads only if the remote file is larger. A re-run whose `decision.json` or arm JSON is
  the same size or smaller is not fetched, the old one stays committed, and finding 2 feeds it back into the next run.
- Fix: add `--force` (`-o`) to the command.
- Verified: yes, calling `download_needed`: same size -> False, 1 byte shorter -> False, bigger -> True.

### 4. GPTQ arms use `act_order=False`
- Where: `e1_lib.py:295`; `e1_run.py:71-79`; plan section 5 says "A2 GPTQ INT2 (act-order, MSE clip)".
- Failure: the change is not in the protocol amendments. If act-order is better on the real model, A2 is weaker than
  the pre-registered baseline, A3 - A2 is inflated and GO can be wrong. The evidence for dropping it is one synthetic
  numpy case (act-order 558 vs plain 307). With heterogeneous column scales, `e1_lib` itself gives the opposite:
  act-order objective is 0.52-0.68x of plain over four seeds.
- Fix: run A2 as pre-registered (`act_order=True`), and if unsure add plain GPTQ as a second baseline and apply GO
  against the better one. Decide and write it down before `core`.
- Verified: the flag and both synthetic comparisons yes; which is better on Qwen2 1.5B is unknown.

### 5. E1b termination mask (also affects the reported `kl_term` of every arm)
- Where: `e1_lib.py:884-911`; `e1_run.py:36-37,153`.
- (a) The needle `tok("\\boxed")` is `["\\", "boxed"]`. The model's split regex (read from its `tokenizer.json`)
  makes `" \\"` and `"$\\"` single pieces, so `" \boxed"`, `"$\boxed"` and `"Answer: \boxed"` never match; only forms
  such as a line-initial `\boxed` do. Checked with that regex and Qwen-1 BPE ranks as a stand-in for the vocabulary.
- (b) Traces are cut at 4096 tokens (pinning) and 6144 (diagnostics). A cut trace has no `</think>`, so it gives no
  termination positions. If that happens to all eight sensitivity traces and no `\boxed` matches, every `kl_term`
  is 0.0 and `choose_pins` returns the first linears in module order (layer 0 onward), with no error. The share of
  traces that will be cut is not known; olympiad-style OpenR1 problems make long traces likely.
- (c) The plan's termination positions include the top-10% teacher-entropy positions (section 1.2 step 3); `term`
  excludes them (`fork` is separate and unused for pinning).
- Fix: generate longer diagnostic traces and keep only those containing `</think>` (no 4096 cut, or crop a window
  around `</think>`); find `\boxed{...}` through decoded-text offsets; OR in the `fork` mask; assert a minimum number
  of `term` positions per trace.
- Verified: (a) yes with the stand-in ranks, (b) and (c) yes with the test tokenizer.

## Medium

### 6. Decode speed
- Where: `e1_lib.py:661-668`, `:788-790`.
- On 4.51.3 to 5.8.1, SDPA receives 12 expanded key/value heads instead of 2 (`repeat_kv`) at every decode step of a
  left-padded batch; 5.27.1 does not. From 4.57.6 on, `_take_cache` also copies the whole KV cache every step (a
  second copy on top of the model's own append).
- Estimate, not measured on a GPU: at 24 rows x 8.4k tokens the cache is 5.8 GB and one step moves roughly 90-100 GB
  on 4.51-5.8 against about 17 GB without the expansion and extra copy. A worst case of about 4-5 h per arm (all
  samples reaching the cap) would put `core` near its 10 h budget, where finding 1 applies.
- Fix: keep the `DynamicCache` object between steps and rebuild only when rows join or leave; for the expansion,
  either pin `transformers==5.27.1` in the notebook (tested here on CPU only) or register an attention function
  that folds query heads into the 2 KV groups. Have smoke print tok/s and the transformers version.
- Verified: head counts and the copy yes; the speed effect no.
- Not a bottleneck: per-column GPTQ is about 37 torch ops per column over 509k columns, roughly 2-5 min per arm at an
  assumed 7-15 us per op. No GPU memory problem found for quantization by hand estimate.

### 7. Budget and ordering
- Where: `e1_run.py:261`, `:378-381`, `:43`.
- `run_arms` restarts `budget_hours` on each call; `e1b` calls it twice, so arm 2's deadline can be about 17 h after
  the start, past Kaggle's 12 h limit. The two `e1b` arms also run one after the other with GPU 1 idle.
- In `core`, A3 (the arm the decision hinges on) starts last.
- Fix: compute one deadline in `main` and pass it down; compute pins first (its own step), then run both `e1b` arms
  in parallel; order `core` as A3, A2, A0.
- Verified: yes (fake clock: 7 h first arm gives a 17 h deadline for the second).

### 8. Notebook assert on failure
- Where: `scripts/build_e1_notebook.py:65`.
- Any failed arm raises and marks the kernel as failed. I believe Kaggle may then not keep `/kaggle/working`, which
  would discard the arms that did finish.
- Fix: print the failure instead of asserting, and check `decision.json` for missing arms.
- Verified: no (Kaggle behaviour not checked).

### 9. Scoring of unfinished outputs
- Where: `e1_lib.py:628-640`.
- `pred` falls back to any `\boxed{}` in the text, so a guess inside an unclosed `<think>` of a length- or loop-cut
  output scores correct. This favours looping arms and feeds the A3 >= 20% threshold.
- Fix: decide before `core`: count only answers after `</think>` (or none when truncated), and log the lenient score
  alongside. The saved text allows rescoring later.
- Verified: yes (`finish_reason` "length" and "loop_stop", unclosed think, both `correct=True`).

### 10. GO/KILL operating characteristics
- Where: `e1_run.py:338-340`; plan sections 4 and 5.
- The plan quotes power 0.78 for +10 points, but GO also needs the observed difference to be >= 10. Simulation with the
  difficulty model of `power_calc.py` (base 15%, normal-approximation CI):

| true mean effect (points) | P(GO) | P(KILL) | P(neither) |
|---|---|---|---|
| 0 | 0.00 | 0.90 | 0.09 |
| 6 | 0.16 | 0.35 | 0.49 |
| 10 | 0.54 | 0.08 | 0.38 |
| 16 | 0.94 | 0.00 | 0.06 |

- Fix: state what "neither" means (for example, run a second rotation seed or more samples) before `core`.
- Verified: by simulation.

## Low

11. **Prefill logits** (`e1_lib.py:762`): logits for every prompt position, 24 x W x 151936 x 2 bytes (10.9 GB at
    W = 1500). A long first-batch prompt can OOM, halving the batch for the rest of the arm. Pass `logits_to_keep=1`
    (works on all six versions above). Prompt lengths of MATH-500 were not measured.
12. **Smoke projection** (`e1_run.py:42,324-329`): 8 requests under batch 24 with a 4096 cap is not representative of
    24 rows at 8192. Use 24 rows and log tok/s against length. Not measured.
13. **E1b boundary** (`e1_run.py:346-347`): `0.40 - 0.50 <= -0.10` is False in floating point, so an exact 10-point
    termination gain does not fire. Add a 1e-9 tolerance. Verified.
14. **KL across sessions**: diagnostic traces are re-sampled each session, so `kl_*` of arms from different sessions
    are not comparable. Restore `data/diag.json` (finding 1). Verified that it is not restored.
15. **Guards**: the finite-logits check uses one calibration window (`e1_run.py:191`); a later fp16 overflow crashes
    the sampler (loud, not silent). `answers_match` swallows any `math_verify` failure (`e1_lib.py:597-604`), so assert
    it works at start-up. Workers are started without `-u` (`e1_run.py:277`), so a killed run can lose log lines.

## Checked, no problem found

- Two-sided rotation, rotated Hessian and de-rotation; GPTQ error feedback (matches the numpy reference).
- Layer-by-layer calibration forward equals the full model exactly on all six versions.
- `torch_dtype=float16` is honoured; chat template appends `<think>\n`; `</think>` is a single token (151649).
- MATH-500 and OpenR1 column names; `math-verify` installs with its parser and handled the answer formats tried
  (fractions, `\$`, thousands separators, `\text{}` units, degrees, percent).
- `machine_shape: NvidiaTeslaT4` is accepted by CLI 2.2.6 and documented there as T4 x2.

## Reproduction

Scripts are in `/tmp/claude-0/s/706855073440/scratchpad/e1review/proofs/` (temporary storage): `stale_output.py` (3),
`actorder.py` (4), `misc.py` (4, 9, 13), `pins.py` and `../qw/boxed.py` (5), `gqa.py` and `cachecopy.py` (6),
`stale_resume.py` (2, 7), `power.py` (10), `layerwise.py`, `dtype.py`. Model and dataset metadata were read from the
public Hugging Face repos through the Hugging Face connector.
