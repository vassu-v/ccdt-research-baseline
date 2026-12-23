---
name: novelty-check
description: Answer "has this been done?" for one research idea, name the closest prior work, and give a verdict (open / partly done / done) with confidence. Use before committing compute to an idea and before writing a contribution claim.
license: MIT
---
# Novelty check

<!-- Stripped from KalarisLabs/research-agent-skills (MIT, see _licenses/KalarisLabs-LICENSE-for-stripped-skills); rewritten to the core steps for ML-systems research. -->

A novelty claim is a claim about absence; it is only as good as the logged search.

## Steps
1. **Split the idea** into four parts: problem, method, setting (models, bits, data), claim.
2. **Run at least 6 distinct queries** mixing those parts with synonyms (e.g. "erase" / "revert" / "regress" / "undo"; "RL" / "RLVR" / "GRPO"; "PTQ" / "GPTQ" / "4-bit").
3. **Read the closest 5** (abstract + limitations + future work). Judge overlap per part: same / partial / different. Title-only evidence lowers confidence.
4. **Name the closest prior work** with an arXiv ID or DOI you opened.
5. **Verdict**: open, partly done (say exactly which part is still new) or done (propose the nearest open variant).
6. **Confidence** follows search completeness: one search engine only = at most medium.

## Rules
- Write "no close prior work found in N queries across <sources>", never "no prior work exists".
- Re-run this check before each new compute phase; fields move monthly.
