# Tasks (topic A)
- [x] T1 Landscape survey: quantization x reasoning/RL models, delta-aware compression, quantization undoing fine-tuning/unlearning/safety. Output topic/survey/landscape.md
- [x] T2 Gap check: hunt for any paper that measures RL-delta erasure or reversion to the parent under PTQ. Output topic/FINDINGS.md (verdict: open / partly done / done)
- [x] T3 Verify model pairs on Hugging Face (parent -> RL child), sizes, licences. Output topic/MODELS.md
- [x] T4 Experiment plan with kill/go rules and power. Output topic/EXPERIMENTS.md
- [x] T5 Notebook E1 (weights + teacher-forced reversion; Kaggle T4). Output notebooks/
- [ ] T6 Run E1 (needs Shorya's compute choice)

Status 2026-12-23 (topic-A lead): T1-T5 done. Gap verdict PARTLY DONE (diagnostic open, PAQ method pieces exist); main risk = erasure may be noise (see FINDINGS.md). T6 waits for Shorya's compute choice (E1 fits a free Kaggle T4, ~2-3 h per pair; run SMOKE first).
