---
name: research-loop
description: Run a long research campaign (many hours, many experiments) with git as the ledger, explicit stop rules and resumable state. Use when asked to "keep researching", run several experiments in a row, or orchestrate subagents on a topic over a long session.
license: Apache-2.0 AND MIT
---
# Research loop

<!-- Pattern adapted from NVIDIA's nemo-rl-auto-research skill (Apache-2.0, github.com/NVIDIA/skills) and KalarisLabs autoresearch (MIT), rewritten for this repo. -->

## Before starting
1. Restate the objective, the metric that decides it, and **stop rules** as values: target metric, number of experiments, deadline, per-run timeout.
2. Read topic/TASKS.md, topic/FINDINGS.md and the last 20 lines of docs/run-log.md. Resume, don't restart.
3. Get the owner's go for anything that costs money (rented GPU, HF Jobs). Free Kaggle runs go through the kaggle workflow.

## Each iteration
1. Pick the next task; write the plan and kill/go rule in topic/EXPERIMENTS.md (experiment-design).
2. Make the change on a short-lived branch named `<topic>/exp-<n>-<slug>`; keep diffs small.
3. Baseline exists? If not, run it first.
4. Launch (Kaggle workflow push), then poll status; never block a session waiting.
5. Pull outputs into results/<slug>/, read them, write the result and decision in topic/FINDINGS.md, append docs/run-log.md, merge or abandon the branch.
6. Checkpoint notes after each step so a new session can resume after compaction or disconnect.

## Subagents
Give each one job, one output file and a self-contained brief. Deep thinking for literature, design and code review; light effort for log parsing. The orchestrator alone edits TASKS.md and reports to the owner.

## Report to the owner
After each phase: the answer first, the cost, the next step, and the skills used (with the methods inside them) in SKILLS_USED.md.
