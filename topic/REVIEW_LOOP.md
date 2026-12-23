# Review loop (in use from 2026-12-23)
| Role | When | Sees | Output |
| --- | --- | --- | --- |
| Skeptical advisor | before any GPU time is queued | plan, config, code | `topic/reviews/advisor_<date>_<run>.md`: blockers, fixes, go / no-go |
| Blind reviewer | when results or the draft change | results and draft with hypothesis, plan and predictions removed | `topic/reviews/blind_<date>.md` |
| Code review, related work | while Kaggle runs | code or literature | `topic/reviews/`, `topic/survey/` |

Rules: no GPU run is queued with an open blocker from the advisor. Each review file ends with a "What changed"
section filled in by the orchestrating session. Reviews are model output, not independent peer review.
