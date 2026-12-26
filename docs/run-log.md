# Run log

date | who | what | result | output
--- | --- | --- | --- | ---
2026-12-23 | Claude (orchestrator) | Repo scaffolded; skills vendored | ok | README.md, CLAUDE.md
2026-12-23 | Claude (topic-B lead) | T1-T4: landscape survey (35 papers opened), angle ideation + gap check, method/experiment plan, E1 notebook (not run) | angle = rotated scalar INT2 init + scale-only on-policy distillation under 8 GPU-h; verdict partly done; OnQ 44.07 vs 71.85 AIME verified | topic/survey/landscape.md, topic/FINDINGS.md, topic/EXPERIMENTS.md, notebooks/E1_rotated_scalar_init.ipynb
2026-12-23 | Claude (orchestrator) | Main: added Anthropic/Google skills, READING, SKILLS_CATALOG, SKILLS_USED, Kaggle workflow | ok | README.md
2026-12-23 | Claude (orchestrator) | Main: swapped Kalaris skills for Anthropic/OpenAI/Google/HF/NVIDIA skills + 5 stripped core skills | ok | SKILLS_CATALOG.md
2026-12-23 | Claude (topic-B) | Gap check round 2; E1 rebuilt (4 stages, 2 GPUs, resume, own batched sampler) and tested on CPU with a tiny random model; no GPU run | verdict still partly done (medium-low); CPU tests pass | topic/FINDINGS.md, topic/EXPERIMENTS.md, scripts/e1_run.py, scripts/tests/test_e1_cpu.py
2026-12-23 | Claude (topic-B) | Method red team, baseline survey, E1 code review; fixed review findings; built S0/S1 no-training runner; all tested on CPU only | hypothesis judged likelier to fail than pass; CPU tests pass; no GPU run | topic/reviews/, scripts/s1_run.py, STATUS.md
2026-12-23 | Claude (topic-B) | Checked topic A's Kaggle smoke before queuing S1 | S1 not queued: smoke kernel had no internet (name resolution failed) | STATUS.md
2026-12-23 | Claude (topic-B) | Queued S0/S1 on Kaggle through kaggle/queue/request.json | queued; result not yet known | kaggle/topic-b-s1.json
2026-12-23 | Claude (topic-B) | S0 weight comparison on CPU (public checkpoints) | 92.9% codes unchanged, zero points identical, median scale change 5.1% | results/s0-local/
2026-12-23 | Claude (topic-B) | Fixed E2 distillation code; close reading of two nearest papers | CPU tests pass; diagnostic partly done | scripts/e2_scale_opd.py, topic/survey/closest_two.md
2026-12-23 | Claude (topic-B) | Read the two closest papers' PDFs (export.arxiv.org) | ThinkBit Table 8 settles scales vs gains; scalar negative test is in Beyond 4 Bits v1 only | topic/survey/closest_two.md
2026-12-23 | Claude (topic-B) | Built E2 runner/notebook/resume and the swap diagnostic (not queued) | CPU tests pass for E1, S1, S2-swap, E2 | scripts/e2_run.py, scripts/s2_swap.py
2026-12-23 | Claude (topic-B) | Paper skeleton with related work and S0 section; checked code-recovery ambiguity | 99.92% of groups unique | topic/PAPER_DRAFT.md
2026-12-23 | Claude (topic-B) | Built the E2 full-parameter arm; fixed eval-time gradient graph | CPU tests pass for all six suites; not queued | scripts/e2_full.py
2026-12-23 | Claude (topic-B) | Method section drafted; fixed scale-gradient mismatch between the two arms and a silent 100-problem fallback in the swap test (before any GPU run) | CPU tests pass | topic/PAPER_DRAFT.md
2026-12-23 | Claude (topic-B) | Set up the review loop and started its first round (advisor, blind, code review) | running | topic/REVIEW_LOOP.md
2026-12-23 | Claude (topic-B) | Fixed six code-review findings in the distillation and swap code; all six test suites pass; nothing queued | done | topic/reviews/e2_s2_code_review.md
2026-12-23 | Claude (topic-B) | Read five closest papers not opened before (subagent) | verdict unchanged: partly done; T5a closed | topic/survey/closest_two.md
2026-12-23 | Claude (topic-B) | S1 report script, re-rounding script (reproduces saved numbers), power note for the S1 gates | done | scripts/s1_report.py, topic/reviews/power_s1.md
2026-12-23 | Claude (topic-B) | S1 session 1 on Kaggle T4 x2 | partial: FP16 80.0%, start 0.0% (forced 33.5%), rotated GPTQ 7.0%; OnQ 113/200; refit crashed | results/qr-topic-b-s1/
2026-12-23 | Claude (topic-B) | Advisor check of an S1 resume | gate already passed by bound (>= 33 points); not queued | topic/reviews/advisor_2026-12-23_s1_resume.md
2026-12-23 | Claude (topic-B) | Faster decoding (fastgen) and CPU refit solve; swap run now finishes S1 arms | CPU tests pass; not queued | scripts/fastgen.py
2026-12-25 | Claude (topic-B) | Owner approved: speed test first, then RL-round prior work and cost | advisor and literature helpers started | STATUS.md
2026-12-25 | Claude (topic-B) | Owner put GPU runs on hold | nothing was queued | STATUS.md
2026-12-25 | Claude (topic-B) | Advisor check of the speed test; prior work on RL after quantization; smaller resume bundles (no GPU) | speed test ready, on hold; RL idea partly done | topic/survey/rl_after_quant.md
2026-12-25 | Claude (topic-B) | Owner's go; queued decoder speed test (swap config, budget 1.0 h) | queued; result not yet known | kaggle/topic-b-s2-swap.json
2026-12-25 | Claude (topic-B) | Termination breakdown of S1 traces (CPU) | start finishes 0/200; FP16 96% right when it finishes | results/qr-topic-b-s1/termination.json
2026-12-25 | Claude (topic-B) | Swap speed test v1 (pushed 12:02 UTC) hung in setup on a dataset stream; quota read 5.81 h left at ~15:45 | added setup retries, watchdog, Kaggle timeout; advisor GO; queued v2 (budget 1 h, timeout 6000 s) | kaggle/topic-b-s2-swap.json
2026-12-25 | Claude (topic-B) | Swap speed test v2 | 149 tok/s per GPU; OnQ 115/198, refit 0/183, swap_scales 0/74 (partial) | results/qr-topic-b-s2-swap/
2026-12-25 | Claude (topic-B) | Queued S1 completion (advisor GO: budget 1.2 h, timeout 5400 s) | queued | kaggle/topic-b-s2-swap.json
2026-12-25 | Claude (topic-B) | S1 completion + first swap cells (v3) | refit 0/200, scales swap 0/100, codes swap 37/92; codes carry the recovery (preliminary) | results/qr-topic-b-s2-swap/
2026-12-25 | Claude (topic-B) | Code-change map (CPU) + method revision draft | 83% of code changes within 0.1 step of a boundary | topic/METHOD_REVISION.md
2026-12-26 | Claude (topic-B) | Queued rest of swap factorial (advisor GO: budget 6.5 h, timeout 25800 s) | queued | kaggle/topic-b-s2-swap.json
2026-12-26 | Claude (topic-B) | Swap factorial v4 | complete: codes share 0.85, gains 0; refit 12.5% disagrees; no location claim | results/qr-topic-b-s2-swap/
