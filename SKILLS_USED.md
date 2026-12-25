# Skills used (running log)

One entry per work session: which skills, which methods inside them, and the
best practices followed. Newest first. Entries before 2026-12-23 11:00 IST used
the full KalarisLabs skills, since replaced (see SKILLS_CATALOG.md).

## 2026-12-23: Topic A, gap check round 2 and E1 preparation

| Skill | Methods applied | Best practice followed |
| --- | --- | --- |
| novelty-check | 11 queries across WebSearch and Hugging Face papers; overlap judged against the closest papers; verdict with confidence | Corrected two round-1 overclaims (DAQ); unopened paper marked "not opened" |
| lit-survey | Query families; snowball from DAQ and the unlearning papers | Cite only what was opened, and say how far it was read |
| hf-papers | Read paper text through the Hugging Face connector (`hf://papers/<id>/paper.md`), since the site is blocked from the shell | Recorded which pages were abstract-only or missing |
| experiment-design | Added a second null (random-offset RTN); known-answer tests (Q = parent, Q = child); amendment written before any real data | Rule only tightened; the loosening question left to the owner |
| quant-eval-gate | INT8 sanity gate wired into the readout; GPTQ checked against RTN on reconstruction error; model commits recorded | Fake-quant in fp16 with a non-finite check |
| openai-jupyter-notebook | Edited the existing notebook cell by cell; ran it top to bottom; resume and config guard | Ran the notebook as Kaggle would get it (bundled), twice |
| anthropic-pdf | pypdf text extraction of 2611.38614, then searched for the lemma, scope and limitations | Read the relevant sections before citing, and said which |
| quant-eval-gate (reference check) | Layer-by-layer comparison of our GPTQ with gptqmodel 7.15.0 | Same Hessian data, settings and metric for both; scope (synthetic layers) stated |
| research-loop (workflow dry run) | Ran the kaggle workflow steps with a stand-in `kaggle` command and a throwaway git remote | No GPU quota used; reported as a simulation, not a Kaggle run |
| research-loop | Read TASKS, FINDINGS and run log first and resumed; git as the ledger | No paid compute; no subagents except one page fetch |

## 2026-12-23: Skill set rebuilt from company repos

| Skill | Methods applied | Best practice followed |
| --- | --- | --- |
| anthropic-skill-creator | Frontmatter with a "use when / not for" description per skill; one job per skill | Short SKILL.md bodies so they load fast and trigger precisely |
| (survey of official repos) | Cloned Anthropic, OpenAI, Google (2 repos), Hugging Face, NVIDIA and Microsoft skill repos; kept only research-relevant skills | Licences copied next to the skills, source commits recorded |

## 2026-12-23: Topic A and B landscape + gap check (two lead agents)

| Skill | Methods applied | Best practice followed |
| --- | --- | --- |
| literature-review | Fixed search boundary (dates, sources, ~35-40 queries per topic); evidence table per paper | Cite only pages actually opened; unopened papers marked "not opened" |
| paper-lookup | Multiple phrasings per question, arXiv 2025-2026 listings, OpenReview | API scripts could not run (arXiv/OpenAlex/S2 blocked from the sandbox); web search used instead, stated in each report |
| citation-verification | Re-opened key numbers (e.g. OnQ Table 1: Qwen3-8B AIME 71.85 BF16 vs 44.07 at 2 bits) | Numbers copied from the paper page, not from summaries |
| novelty-prior-art-check | Decomposed each idea into problem / method / setting / claim; overlap matrix (`overlap_matrix.py`) for topic B | Verdicts given with confidence; confidence lowered because only one search source was available |
| research-ideation | Generated 4-6 angles for topic B; `evaluate_matrix.py` weighted scoring with +/-10% weight sensitivity | Top candidates scored too close to separate, so the pick was flagged as judgement |
| hypothesis-generation | Falsifiable hypotheses, rival explanations (noise vs erasure for topic A) | Kill and go rules written before any run |
| scientific-critical-thinking | Checked metric logic; found a sign error in topic A's reversion index (R < 0.5 means "closer to RL", noise gives ~0.5) | Corrected in CONTEXT.md rather than silently changed |
| experimental-design | Controls: shuffled-delta and noise controls, SFT-vs-RL children from the same parent | Unit of replication = model pair, not token |
| statistical-power | Simulated power: MATH-500 needs >= 4 samples per problem for +/-2.4 points; AIME alone is underpowered | Sample sizes set before running |
| llm-compression | Fake-quant RTN/GPTQ written in pure PyTorch; package facts (gptqmodel current, auto-gptq stale since 2024-03) | Before/after evaluation with identical decoding |
| evaluating-llms-harness | MATH-500, GSM8K, AIME setup; termination and loop rates | Same prompts and sampling settings for every arm |

## 2026-12-23: Quantization and optimization scouting (four scouts)

| Skill | Methods applied | Best practice followed |
| --- | --- | --- |
| literature-review | Search boundary, ~30-45 searches per area, landscape of 15-25 papers per area | Cite only opened pages |
| research-ideation | ~12-14 ideas per area, ranked with `evaluate_matrix.py` | Devil's-advocate objection per top idea |
| hypothesis-generation | Falsifiers and kill rules for each top idea | Cheapest falsifying experiment first |
| novelty-prior-art-check | Manual overlap matrices; killed ideas listed with the papers that cover them | "Not found in our search" never stated as "new" |
| llm-compression, nanogpt, ml-training-recipes | Sizing runs to a free T4 or one rented GPU | Runtimes labelled as estimates |

## 2026-12-22: First scouting round (broad CS topics)

See `docs/scouting/` and the earlier Doc; same skills, broader fields.

### 2026-12-23: E2 harness (subagent build, orchestrator check)
- **experiment-design**: sharded arms (one config per shard), resume, time budget, a smoke config whose numbers are declared not results.
- **quant-eval-gate**: reused E1's quantizers so E1 and E2 quantize the same way.
- **openai-jupyter-notebook**: notebook kept thin over a script that can be tested offline.
- Best practices: offline toy test before any GPU time; orchestrator reran the test, read the diff to the shared bundler and confirmed the E1 bundle is unchanged.
- Not tested: GPU/fp16, Kaggle, real models, batch-32 memory, AIME24 loading, resume through kernel_sources. vLLM backend not implemented.

### 2026-12-23: E1 weight level on P1
- **experiment-design**: read against the pre-registered prediction; permuted-delta and noise controls; bootstrap intervals over matrices, with their limit stated (one pair).
- **quant-eval-gate**: INT8 row as sanity check (pi 1.000).
- **research-loop**: pinned model revisions and code commit; results and ledger in git.

### 2026-12-23: E1 reviews and amendment A3
- **experiment-design**: null distribution over quantizer seeds, damage-matched controls, injected positive control, joint rule for two primaries; tighten/loosen kept separate and loosenings left to the owner.
- **research-loop**: two independent subagent reviewers (code, design), claims checked before changes, both reports in `topic/review/`.
- Best practices: all changes made before any function-level result; data already seen is stated in the amendment.

### 2026-12-23: first Kaggle runs
- **openai-gh-fix-ci**: read the Actions job log and the Kaggle kernel log to find each failure (empty variable, then no internet) before changing anything.
- **research-loop**: queued push, status and output through git; each outcome recorded in the run log.

### 2026-12-23: work during the full E1 run
- **experiment-design**: replication pair prepared before P1 results, with its one setting change written down first.
- **quant-eval-gate**: E2 precision aligned with E1.
- Paper skeleton drafted by a subagent from repo files only; unsupported claims listed and kept out.
- A6: trace-calibrated GPTQ arm added as report-only before any result (experiment-design: confound named, primary rules untouched).
- quant-eval-gate: checked that the add-on run cannot change the earlier variants or the verdict before queuing anything.
- Weight-level replication on P4/C1, reported as descriptive only; anomalies (zeros, MXFP4) flagged rather than interpreted.
- E2-A1: rule changed with owner approval before E2 data; damage matched on a quantity that is not the endpoint.
- Review loop on E2-A1: advisor found a false-positive path (flat damage read as reversion); fixed before any E2 data.
- Paper draft updated by a helper from repo files only; E2 sample-count rule written before E2 data.
- E1 readout: verdict taken from the pre-registered rules; W4 and rho numbers reported as descriptive only; blind reviewer asked to judge the numbers.

### 2026-12-25: E1 write-up and E2 gate (no GPU)
- **experiment-design**: kill rules on the plan; advisor review before GPU time re-costed it from our own log and stopped it.
- Skills otherwise: none loaded; review loop in topic/review/LOOP.md.

### 2026-12-25: paper and venues
- lit-style sourcing rule kept: unopened venue pages marked as not opened; blind review of the draft (topic/review/LOOP.md).
- Citation recheck of the paper; submission checklist with anonymisation; fee claims labelled by how they were checked.
- anthropic-pdf style check: rendered every page before delivery; figures regenerated from the run summary by script.
