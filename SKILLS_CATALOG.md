# Skills catalog

22 vendored skills in `.claude/skills/`. Claude Code loads them automatically
when the repo is opened. Licenses are in `.claude/skills/_licenses/`, source
commits in `.claude/skills/_licenses/SOURCE_COMMIT.txt`.

## Research method (KalarisLabs/research-agent-skills, MIT)

Source: https://github.com/KalarisLabs/research-agent-skills. Curated from
K-Dense claude-scientific-skills (MIT) and Orchestra AI-Research-SKILLs (MIT).

| Skill | Use it for | Key methods inside |
| --- | --- | --- |
| literature-review | Landscape surveys | Fixed search boundary, cite-only-opened rule, evidence tables |
| paper-lookup | Finding papers | Multi-source search plans (arXiv, OpenAlex, Semantic Scholar) |
| citation-verification | Checking every citation exists and says what we claim | ID and claim checks |
| research-ideation | Generating and ranking ideas | Lenses (tension hunting, boundary probing), `evaluate_matrix.py` weighted scoring with sensitivity |
| hypothesis-generation | Turning ideas into testable claims | Rival explanations, falsifiers, kill/go rules |
| novelty-prior-art-check | Is it new? | Decompose into problem/method/setting/claim, `overlap_matrix.py`, verdict with confidence |
| autoresearch | Long-running autonomous research loops | Plan, run, read results, revise; stop rules |
| experimental-design | Designing runs | Unit of replication, controls, blocking, pre-registration |
| statistical-power | Seeds and sample sizes | Power by simulation, minimum detectable effect |
| scientific-critical-thinking | Stress-testing claims | Pitfall lists (pseudoreplication, multiplicity, post-hoc power) |
| llm-compression | GPTQ, AWQ, HQQ, bitsandbytes, pruning | Before/after evaluation gate; package maintenance facts |
| knowledge-distillation | Recovering low-bit models | Logit/KL distillation recipes |
| ml-training-recipes | Training runs on one GPU | LR, schedule and batch recipes |
| evaluating-llms-harness | Benchmarks | lm-evaluation-harness usage, identical decoding settings |
| fine-tuning-with-trl, llm-rl-frameworks | RL baselines (GRPO) | TRL / verl recipes |
| experiment-tracking | Logging runs | W&B / local logs, run naming |
| reproducibility-statement, ml-paper-writing | Writing the paper | Venue checklists, reproducibility sections |

## From Anthropic (anthropics/skills, Apache-2.0)

Source: https://github.com/anthropics/skills

| Skill | Use it for |
| --- | --- |
| anthropic-pdf | Reading paper PDFs: text, tables and figures out of arXiv PDFs |
| anthropic-skill-creator | Writing new project-specific skills (e.g. a "run-kaggle-experiment" skill) and evaluating them |

## From Google (google-gemini/gemini-skills, Apache-2.0)

Source: https://github.com/google-gemini/gemini-skills

| Skill | Use it for |
| --- | --- |
| google-gemini-api-dev | Calling Gemini as an independent second reviewer of plans and drafts (cross-model review catches blind spots) |

Google's other official repo, https://github.com/google/skills (Apache-2.0),
was checked on 2026-12-23. Its skills are about Google Cloud, GKE, Firebase and
developer docs, with no research-method skills, so none were vendored.

## Not vendored, worth knowing

- Orchestra AI-Research-SKILLs (MIT), https://github.com/Orchestra-Research/AI-Research-SKILLs:
  per-tool skills for GPTQ, AWQ, HQQ, GGUF, lm-evaluation-harness. Kalaris
  merged these into `llm-compression` and `evaluating-llms-harness`.
- K-Dense claude-scientific-skills (MIT), https://github.com/K-Dense-AI/claude-scientific-skills:
  broad science skills; the research-method ones are already in Kalaris.
