# Skills used (running log)

One entry per work session: which skills, which methods inside them, and the
best practices followed. Newest first. Entries before 2026-12-23 11:00 IST used
the full KalarisLabs skills, since replaced (see SKILLS_CATALOG.md).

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
