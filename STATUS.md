# Status: topic B (efficient 2-bit)

Updated 2026-12-23, about 09:30 UTC. **Nothing has run on a GPU yet.**

## Worked
- Gap check round 2: "partly done", confidence medium-low (`topic/FINDINGS.md` section 5).
- E1 (four Kaggle stages) and S0/S1 (no training, public checkpoints) run end to end on CPU with a tiny random model, including resume.
- Code review of E1 found five high-severity problems; all high and medium findings are fixed (`topic/reviews/e1_code_review.md`).
- Baseline survey (`topic/survey/baselines.md`): public 2-bit Qwen3 checkpoints exist to evaluate.

## Did not work / bad news
- Red team: the hypothesis (rotated scalar start + scales-only recovery) is judged more likely to fail than pass. A close published test failed (2610.28537, App. A.7).
- ThinkBit lists on-policy distillation after quantization as future work and already trains scales and norms offline (scoop risk).
- ThinkBit figures in our docs did not match the paper mirror; corrected.
- arXiv, huggingface.co downloads and GitHub Actions are blocked from this container: no real weights, no Kaggle runs from here.
- Three December 2026 papers seen only as search excerpts. The code reviewer was cut off by a usage limit after writing its report.

## Next
1. Run S1 (about 3 T4-h, estimate): it shows whether the public checkpoints behave and where the recovery sits (codes or scales).
2. Run E1 smoke, then core.
3. Only then write the E2 training code. The draft `scripts/e2_scale_opd.py` is untested and crashes on first call.

## Kaggle runs
- Since commit 9fc7ccb a run can be started by pushing `kaggle/queue/request.json`
  (`{"action": "push|status|output", "config": "kaggle/<name>.json", "note": "<unique>"}`). No clicks needed.
- The orchestrator session reports the Kaggle secret and username variable are set. Not yet proven by a run.
- **Waiting (10:10 UTC):** topic A's smoke run goes first; its branch has no run request and no smoke results yet.
  Then queue `kaggle/topic-b-s1.json` (push, then status, then output).
