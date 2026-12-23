# quant-research

Research workspace for two low-bit quantization projects, run by Claude agents
(orchestrator + subagent swarm) with GPU runs on Colab, Kaggle, a rented GPU or
Hugging Face Jobs.

| Branch | Topic | One-line question |
| --- | --- | --- |
| `topic-a-quant-undoes-rl` | Quantization undoes RL | Does low-bit PTQ erase the small, sparse RL update of a reasoning model and push it back toward its pre-RL parent? Can a parent-anchored quantizer stop that? |
| `topic-b-efficient-2bit` | Efficient 2-bit for reasoning models | 2-bit weight quantization works on perplexity but collapses on long reasoning (AIME). Is there a method that is both cheap (scalar grids, standard kernels) and keeps reasoning accuracy? |

`main` holds only shared infrastructure: the orchestration guide, vendored
research skills, scouting reports and shared scripts. Each topic branch adds
`topic/` with context, a reading list, tasks and experiments.

## Layout

```
CLAUDE.md                 orchestration guide for agents (read first)
.claude/skills/           vendored research skills (MIT, KalarisLabs/research-agent-skills)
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
| Hugging Face Jobs | Scripted GPU jobs billed to the HF account | Only with the owner's explicit go |

## Sources for the vendored skills

- KalarisLabs/research-agent-skills (MIT): https://github.com/KalarisLabs/research-agent-skills
  (commit in `.claude/skills/_licenses/SOURCE_COMMIT.txt`). Its upstreams are
  K-Dense claude-scientific-skills and Orchestra AI-Research-SKILLs; their MIT
  notices are in `.claude/skills/_licenses/`.
