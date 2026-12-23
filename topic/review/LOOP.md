# Review loop (set up 2026-12-23, at Shorya's request)

| Role | When | Sees | Writes |
|---|---|---|---|
| Skeptical advisor | before any GPU time: every new plan, config or change to one | everything | `review/advisor-<date>-<topic>.md` |
| Blind reviewer | whenever results or a results draft appear | a packet of numbers and method facts only; no hypothesis, plan, rules or repo | `review/blind-<date>-<topic>.md` |
| Helpers (in parallel) | while Kaggle runs: code review, related work | as needed | `review/code-<date>-<topic>.md` or the file they are asked for |

Rules: a GPU run is queued only after the advisor's blocking points are fixed or answered in writing, and within the
budget in `STATUS.md`. Each review ends with "What we changed" (added by the orchestrator). Pre-registered rules are
not edited on a reviewer's word once their results exist; a disagreement is reported beside the verdict.
