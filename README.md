# ccdt-research-baseline


GitHub: https://github.com/vassu-v/ccdt-research-baseline (main + one branch per topic).

Research workspace for two low-bit quantization projects, run by Claude agents
(orchestrator + subagent swarm) with GPU runs on Colab, Kaggle, a rented GPU or
Hugging Face Jobs.

| Branch | Topic | One-line question |
| --- | --- | --- |
| `topic-a-quant-undoes-rl` | Quantization undoes RL | Does low-bit PTQ erase the small, sparse RL update of a reasoning model and push it back toward its pre-RL parent? Can a parent-anchored quantizer stop that? |
| `topic-b-efficient-2bit` | Efficient 2-bit for reasoning models | 2-bit weight quantization works on perplexity but collapses on long reasoning (AIME). Is there a method that is both cheap (scalar grids, standard kernels) and keeps reasoning accuracy? |

`main` holds only shared infrastructure: the orchestration guide, vendored
research skills (`SKILLS_CATALOG.md`), foundational papers (`READING.md`), the
skills log (`SKILLS_USED.md`), scouting reports, the Kaggle workflow and shared
scripts. Each topic branch adds
`topic/` with context, a reading list, tasks and experiments.

## Layout

```
CLAUDE.md                 orchestration guide for agents (read first)
.claude/skills/           18 skills: 13 from Anthropic, OpenAI, Google, Hugging Face, NVIDIA + 5 lean research skills
docs/scouting/            Dec 2026 scouting reports that led to these topics
docs/run-log.md           append-only log of every agent session and GPU run
scripts/                  shared helpers (fake-quant, eval wrappers)
notebooks/                Colab / Kaggle notebooks (one per experiment)
topic/                    (topic branches only) CONTEXT.md, READING.md, TASKS.md, FINDINGS.md
```

## Compute options

| Where | Good for | Notes |
| --- | --- | --- |
| Kaggle (free, 2x T4 or P100, 30 h/week) | Weight-level and teacher-forced diagnostics, 1.5B models | fp16 only (no bf16); 12 h session limit |
| Colab free / Pro | Same as Kaggle; Pro gives A100/L4 | Sessions can drop; checkpoint often |
| Rented single GPU (4090 / A100) | vLLM generation at 8k-16k tokens, 7-8B models | 8-9 h runs |
| Hugging Face | Model weights and checkpoints later (not code) | Paid Jobs only with the owner's explicit go |

## Running experiments on Kaggle from GitHub

Each experiment has a config in `kaggle/<name>.json` (on its topic branch):

```json
{"slug": "qr-topic-a-e1", "notebook": "notebooks/E1_reversion_diagnostic.ipynb",
 "scripts": ["scripts/e1_reversion.py"], "gpu": true}
```

The `kaggle` workflow (`.github/workflows/kaggle.yml`, run from the Actions tab
with "Run workflow", picking the branch) does three things:

- **push**: bundles the notebook with its helper scripts and runs it on Kaggle's
  free GPU, as a private kernel.
- **status**: shows whether the run is queued, running, finished or failed.
- **output**: downloads the run's outputs into `results/<slug>/` and commits
  them to the same branch, so agents can read them. Files over 50 MB are dropped.

`env` (variables set in the notebook) and `accelerator` (default
`NvidiaTeslaT4`) are optional config keys.

### Topic A, experiment E1

1. Do the one-time setup below.
2. Actions tab > **kaggle** > Run workflow. Branch `topic-a-quant-undoes-rl`,
   action `push`, config `kaggle/topic-a-e1-smoke.json`.
3. Same form with action `status` until it says complete, then action `output`.
   The results are committed to `results/qr-topic-a-e1-smoke/`.
4. If the smoke run is clean, repeat with `kaggle/topic-a-e1.json` (the real
   run, estimated 2-4 h). Smoke numbers are not results.

### One-time setup (owner only)

1. On kaggle.com: Settings > API > create a new API token. Kaggle needs a
   phone-verified account for GPU and internet in notebooks.
2. In this GitHub repo: Settings > Secrets and variables > Actions >
   **New repository secret**, name `KAGGLE_API_TOKEN`, value = the token.
3. Same page, **Variables** tab: new variable `KAGGLE_USERNAME` = your Kaggle
   username.

Agents never see or handle the token. You can also skip the workflow: open the
notebook in Kaggle (File > Import notebook > GitHub), turn on GPU and internet,
run it, and upload the output files to `results/<slug>/`.

## Sources for the skills

Full list with licenses in `SKILLS_CATALOG.md`. Official repos used:
Anthropic (https://github.com/anthropics/skills), OpenAI
(https://github.com/openai/skills), Google
(https://github.com/google-gemini/gemini-skills), Hugging Face
(https://github.com/huggingface/skills) and NVIDIA
(https://github.com/NVIDIA/skills). Five short research-method skills were
written for this repo, four of them stripped from
KalarisLabs/research-agent-skills (MIT).
