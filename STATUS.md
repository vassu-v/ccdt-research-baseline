# Status: topic B (efficient 2-bit)

Updated 2026-12-23, about 09:30 UTC. **No GPU results yet.**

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
- Start a run by pushing `kaggle/queue/request.json` (`{"action": "push|status|output", "config": ..., "note": ...}`).
- **S1** (`kaggle/topic-b-s1.json`) pushed 11:43 UTC, still running at 13:44 UTC.

## While S1 runs (no GPU used)
- **S0 done on CPU** (`results/s0-local/`): 7.1% of codes differ, scales differ by 5.1% (median), zero points are
  identical, norm gains differ slightly. Rescaling the start codes explains only 5.4% of the weight change.
- **E2 distillation code fixed**, CPU tests pass (`scripts/tests/test_e2_cpu.py`). Not run on a GPU; no runner,
  notebook or Kaggle resume yet.
- **Novelty** (`topic/survey/closest_two.md`): the "which stored part carries recovery" diagnostic is partly done;
  the swap test looks open (short search, most paper tables not readable here).

## Caution
`scripts/e1_lib.py` changed after S1 was bundled. If S1 is cut and must resume, bundle it from commit `b95b171`,
or finished arms are redone.

## Needs Shorya
Nothing right now.
