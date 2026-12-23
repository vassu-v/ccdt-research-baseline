# Skills catalog

18 skills in `.claude/skills/`. Claude Code loads them automatically when the
repo is opened. 13 come unchanged from official company repos; 5 are short
core versions we wrote for jobs no company skill covers. Licenses are in
`.claude/skills/_licenses/`, source commits in `_licenses/SOURCE_COMMIT.txt`.

## From company repos (unchanged)

| Skill | From | License | Use it for |
| --- | --- | --- | --- |
| hf-papers | [Hugging Face](https://github.com/huggingface/skills) | Apache-2.0 | Reading paper pages and metadata (authors, linked models, code) |
| hf-trl-training | Hugging Face | Apache-2.0 | SFT, DPO and GRPO with TRL (RL baselines for topic A) |
| hf-trackio | Hugging Face | Apache-2.0 | Logging and comparing training runs |
| hf-mem | Hugging Face | Apache-2.0 | Checking whether a model fits a T4 / 4090 / A100 before running |
| hf-cli | Hugging Face | Apache-2.0 | Downloading models, uploading quantized weights later |
| hf-datasets | Hugging Face | Apache-2.0 | Pulling MATH-500, GSM8K, calibration sets via the Dataset Viewer API |
| nvidia-modelopt-quant-recipe-search | [NVIDIA](https://github.com/NVIDIA/skills) | Apache-2.0 + CC-BY-4.0 | Strategy for searching quantization recipes (metrics, baselines, sensitivity). It refers to other ModelOpt skills we did not vendor; use its search logic, not its commands |
| openai-jupyter-notebook | [OpenAI](https://github.com/openai/skills) | Apache-2.0 | Writing clean experiment notebooks (our Kaggle runs) |
| openai-define-goal | OpenAI | Apache-2.0 | Turning a vague aim into a measurable goal with success criteria |
| openai-gh-fix-ci | OpenAI | Apache-2.0 | Debugging failing GitHub Actions runs (the Kaggle workflow) |
| anthropic-pdf | [Anthropic](https://github.com/anthropics/skills) | Apache-2.0 | Extracting text, tables and figures from paper PDFs |
| anthropic-skill-creator | Anthropic | Apache-2.0 | Writing and testing new project skills |
| google-gemini-api-dev | [Google](https://github.com/google-gemini/gemini-skills) | Apache-2.0 | Calling Gemini as an independent second reviewer of plans and drafts |

## Written for this repo (stripped core)

No company publishes research-method skills (survey, novelty, experiment
design), so these are short rewrites. The first four are stripped from
KalarisLabs/research-agent-skills (MIT): each kept only the steps and rules we
actually use, dropping the API scripts (blocked here), long references and
non-ML fields.

| Skill | Kept from the original | Dropped |
| --- | --- | --- |
| lit-survey | Fixed search boundary, open-before-cite, one-line-per-paper table, snowballing | API scripts, systematic-review machinery, non-ML sources |
| novelty-check | Split into problem / method / setting / claim, 6+ queries, closest prior work, verdict with confidence | Grant, patent and trial registries; scripted overlap matrix |
| experiment-design | Prediction with a number, rival explanation and control, unit of replication, power, pre-written kill/go rules | Clinical and lab design content, long statistics references |
| quant-eval-gate | Before/after evaluation gate, package maintenance facts | Per-tool tutorials for five libraries |
| research-loop | Stop rules, git as ledger, resumable notes, baseline first (pattern from NVIDIA's nemo-rl-auto-research, Apache-2.0, plus Kalaris autoresearch) | NeMo-specific launch and cluster steps |

## Checked and not used

- google/skills (Apache-2.0): Google Cloud, GKE, Firebase; nothing for research.
- microsoft/skills (MIT): Azure and Microsoft 365 SDKs; nothing for research.
- OpenAI's other curated skills: deployment, Figma, Notion; not research.
- Hugging Face's other skills: Spaces, Gradio, SageMaker deployment.
- NVIDIA's other 700+ skills: mostly NeMo, BioNeMo and TAO pipelines.
