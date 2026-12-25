# Run log

date | who | what | result | output
--- | --- | --- | --- | ---
2026-12-23 | Claude (orchestrator) | Repo scaffolded; skills vendored | ok | README.md, CLAUDE.md
2026-12-23 | Claude (topic-A lead) | T1-T5: survey (37 papers), gap check, 7 verified pairs + SFT controls, E1-E3 plan with power, E1 notebook + library (syntax-checked only, not run) | gap verdict PARTLY DONE; biggest risk erasure-vs-noise | topic/survey/landscape.md, topic/FINDINGS.md, topic/MODELS.md, topic/EXPERIMENTS.md, notebooks/E1_reversion_diagnostic.ipynb, scripts/e1_reversion.py
2026-12-23 | Claude (orchestrator) | Main: added Anthropic/Google skills, READING, SKILLS_CATALOG, SKILLS_USED, Kaggle workflow | ok | README.md
2026-12-23 | Claude (orchestrator) | Main: swapped Kalaris skills for Anthropic/OpenAI/Google/HF/NVIDIA skills + 5 stripped core skills | ok | SKILLS_CATALOG.md
2026-12-23 | Claude (topic-A, round 2) | Gap check round 2; E1 code, notebook and Kaggle configs fixed and run on a toy random-weight pair on CPU (no real models, no Kaggle run) | verdict still PARTLY DONE, narrower; E1 ready for smoke run; amendment A1 (before any data) | topic/FINDINGS.md, topic/EXPERIMENTS.md 1.7
2026-12-23 | Claude (topic-A, round 2) | Pre-registration of E1 (EXPERIMENTS.md with A1) | plan fixed at commit c7b14cc, before any real-model data | topic/EXPERIMENTS.md
2026-12-23 | Claude (topic-A, round 2) | Opened 2611.38614; added measure A2; tried local weight-level E1 on P1 | weight download blocked (cas-server.xethub.hf.co); no real-model data yet | topic/FINDINGS.md
2026-12-23 | Claude (topic-A, round 2) | Tried to start the kaggle smoke run (workflow dispatch) | refused, HTTP 403; no run, no GPU time. Workflow steps pass with a stand-in kaggle command | .github/workflows/kaggle.yml
2026-12-23 | Claude (topic-A, round 2) | GPTQ vs gptqmodel 7.15.0 on synthetic layers | error ratio 1.0000 in 4 of 4 cases | topic/EXPERIMENTS.md 1.7
2026-12-23 | Claude (topic-A, subagent, checked by orchestrator) | Built E2 generation harness; kaggle_bundle.py now passes optional dataset/kernel sources | toy CPU test passes, E1 bundle unchanged; not run on GPU, Kaggle or real models; no results | scripts/e2_generate.py, scripts/test_e2_toy.py
2026-12-23 | Claude (topic-A) | E1 weight-level run on real P1 pair (CPU, code 9424c92) | pi 1.011 at INT4, same as permuted delta; no weight-level sign of erasure; not the go/no-go | results/e1-weights-local/, topic/FINDINGS.md
2026-12-23 | Claude (topic-A) | E1 code review (subagent), findings checked, code fixed before any function-level data: per-trace ratio mean as in plan 1.3, GPTQ seed pooling, grid-level masking, top_k=0, stale-script import; MXFP4 1.59 traced to bf16 lattice | toy tests pass | topic/review/e1-code-review.md
2026-12-23 | Claude (topic-A) | E1 design review (subagent), checked; amendment A3 (stricter GO/PIVOT) adopted and coded before any function-level data; loosenings L1-L3 left to the owner | toy test passes; not run on real models or GPU | topic/EXPERIMENTS.md 1.7, topic/review/e1-design-review.md
2026-12-23 | Claude (topic-A) | E1 weight-level rerun with grid-level masking (code 77eeaa6) | pi unchanged; INT4: 0.3% of weights change level, 96% in the RL direction | results/e1-weights-local/
2026-12-23 | Claude (topic-A) | Bundled E1 smoke notebook (with A3) run offline on toy models, CPU | all cells run; verdict STOP on toy INT8 gate, expected to mean nothing on toy data; not a Kaggle run | notebooks/E1_reversion_diagnostic.ipynb
2026-12-23 | Claude (topic-A) | Queued the E1 smoke run on Kaggle through kaggle/queue/request.json | queued; result not yet known | kaggle/topic-a-e1-smoke.json
2026-12-23 | Claude (topic-A) | Queued E1 smoke run (Actions run 51306069861) | failed at Check setup: KAGGLE_USERNAME variable empty; nothing sent to Kaggle | .github/workflows/kaggle.yml
2026-12-23 | Claude (topic-A) | Requeued E1 smoke run (Actions run 51308699491) | kernel version 1 pushed to Kaggle; result not yet known | kaggle/topic-a-e1-smoke.json
2026-12-23 | Claude (topic-A) | E1 smoke run on Kaggle; workflow push, status, output | workflow works end to end; kernel ERROR: no internet, model download failed; no results | results/qr-topic-a-e1-smoke/
2026-12-23 | Claude (topic-A) | Requeued E1 smoke run after Kaggle phone verification | queued; result not yet known | kaggle/topic-a-e1-smoke.json
2026-12-23 | Claude (topic-A) | Owner adopted L1; recorded as A4 and coded before the full run and before reading any smoke output | toy test passes | topic/EXPERIMENTS.md 1.7
2026-12-23 | Claude (topic-A) | E1 smoke v2 on Kaggle T4: ran end to end (1749 s), INT8 and second-pass checks passed, fp16 delta check failed (cos 0.986 < 0.99) | A5: run in float32; smoke v3 queued; 4-trace numbers are not results | results/qr-topic-a-e1-smoke/
2026-12-23 | Claude (topic-A) | E1 smoke v3 (float32) on T4: 1883 s, sanity gate passed (delta cos 1.0, second pass exact); output download had skipped some same-size files, restored from the run's zip | pipeline clean; 4-trace numbers are not results | results/qr-topic-a-e1-smoke/
2026-12-23 | Claude (topic-A) | Queued the full E1 run on P1 (float32, A3-A5) | queued; estimate 4.5-8 h, not measured | kaggle/topic-a-e1.json
2026-12-23 | Claude (topic-A) | While full E1 runs: report script, per-bin pooling fix, E2 in float32, P4 configs | toy tests pass; nothing queued | scripts/e1_report.py, kaggle/topic-a-e1-p4.json
2026-12-23 | Claude (topic-A, subagent) | Drafted paper skeleton and related work; no results in it beyond P1 weight level | draft; open points: PIVOT rule has no rho condition, 2612.01177 v2 needs a re-read | topic/PAPER_SKELETON.md
2026-12-23 | Claude (topic-A, subagent) | Re-read 2612.01177 v2 (KL weighting now only an exploratory control); opened GPTQ and AWQ; Schuchman, Gray-Stockham, Kim et al. still not opened | skeleton and landscape updated; E3 list unchanged | topic/FINDINGS.md (correction section)
2026-12-23 | Claude (topic-A) | Coded report-only trace-calibrated GPTQ arm (A6) and its add-on config, while full E1 runs | toy tests pass; not queued | topic/EXPERIMENTS.md 1.7
2026-12-23 | Claude (topic-A) | Tested the A6 add-on resume against the running code on toy models; added the main E1 figure to the report script | earlier variants and verdict identical after add-on | scripts/e1_report.py
2026-12-23 | Claude (topic-A) | Weight-level E1 on P4 (RL) and C1 (SFT), CPU | no weight-level erasure; P4 delta 73% exact zeros, cause unchecked | results/e1-weights-local/
2026-12-23 | Claude (topic-A) | Checked P4's exact zeros in the weight delta | consistent with bfloat16 rounding of a small update; P4 is a weak replication pair | topic/FINDINGS.md
2026-12-23 | Claude (topic-A) | E2 amendment E2-A1 (damage-matched noise, paired three-way noise test), approved by Shorya, before any E2 data | toy test passes; advisor check pending; no GPU run | topic/EXPERIMENTS.md 2
2026-12-23 | Claude (topic-A) | Reran P1 weight level on CPU with the per-bin pooling fix | pooled retention unchanged | results/e1-weights-local/P1_r1distill_to_deepscaler
2026-12-23 | Claude (topic-A) | E2-A2: parent noise control and parent-vs-child requirement, round-wise sampling, no partial verdicts | toy test passes; no GPU run | topic/EXPERIMENTS.md 2
2026-12-23 | Claude (topic-A) | Updated STATUS with E2 cost after the added control; asked a helper to bring the paper draft up to date | no GPU run queued | STATUS.md
2026-12-23 | Claude (topic-A, with helper) | Paper draft brought to A7/E2-A2 and three-pair weight results; numeric rule for choosing k in E2 | no function-level results | topic/PAPER_SKELETON.md
2026-12-23 | Claude (topic-A) | Added a clean time limit (default 10.5 h) to E1 for any rerun; stop-then-resume matches an uninterrupted toy run. The running job does not have it | tested; nothing queued | scripts/e1_reversion.py
2026-12-23 | Claude (topic-A) | Full E1 on P1: sanity ok; RTN-W3 PIVOT, GPTQ-W3 AMBIGUOUS (null band too wide), joint AMBIGUOUS | one pair; about 9.5 h GPU | results/qr-topic-a-e1-reversion/
2026-12-25 | Claude (topic-A, with helper) | E1 P1 numbers written into the paper draft with blind-review caveats; E2 'core' alias now includes p_noise_w3; no GPU | ambiguous-outcome step (N=128, add P4) not run | topic/PAPER_SKELETON.md
2026-12-25 | Claude (topic-A, with advisor) | E2 gate re-costed from E1's timing: 30-50 session hours, earlier estimates wrong; fixed unequal-k crash and added gate readout | nothing queued; on hold | topic/E2_GATE_PLAN.md
2026-12-25 | Claude (topic-A, with helpers) | Short E1 paper drafted; venue shortlist from search summaries only (venue sites blocked, fees unconfirmed) | blind review pending; nothing submitted | topic/PAPER.md, topic/VENUES.md
2026-12-25 | Claude (topic-A, with helpers) | Paper fixed against blind peer review (15 items); corrected GPTQ pooled-draws wording | citations other than four unchecked; no code/data link yet | topic/PAPER.md
2026-12-25 | Claude (topic-A, with helper) | Citations rechecked (27 opened, 5 sentences fixed); venues updated (fee pages unverified); TMLR submission checklist | nothing submitted; open: public repo vs double-blind, TMLR LLM-use expectations | topic/SUBMISSION_PLAN.md
2026-12-25 | Claude (topic-A, with helper) | Paper typeset in TMLR LaTeX (anonymous), 11 pages, figures and BibTeX; page overview checked | nothing submitted | topic/paper/main.pdf
