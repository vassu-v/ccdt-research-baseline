# Tasks (topic B)
- [x] T1 Landscape survey: 2-bit weight quantization (PTQ, VQ, QAT, distillation) with focus on reasoning benchmarks. Output topic/survey/landscape.md (35 opened papers, 2026-12-23)
- [x] T2 Pick the most promising angle and gap-check it hard. Output topic/FINDINGS.md (angle: budgeted rotated-scalar init + scale-only on-policy distillation; verdict partly done / incremental, medium-low confidence)
- [x] T3 Method proposal with baselines (QTIP, GSQ, GPTQ/GPTAQ, ParetoQ), metrics, compute. Output topic/EXPERIMENTS.md
- [x] T4 Notebook E1 (smallest falsifying experiment). Output notebooks/E1_rotated_scalar_init.ipynb (built from scripts/e1_lib.py and scripts/e1_run.py by scripts/build_e1_notebook.py); never run on a GPU
- [x] T4b E1 code tested on CPU with a tiny model (`scripts/tests/test_e1_cpu.py`), bugs fixed, split into four Kaggle stages (`kaggle/topic-b-e1-*.json`)
- [ ] T5 Run E1 smoke, then core (needs Shorya: Kaggle secret and variable, then "Run workflow")
- [ ] T5a Before E2: read 2612.24291, 2612.12635, 2612.33476 in full (arXiv is blocked here; only excerpts seen). OnQ appendix done.
- [ ] T6 E2 matched-budget 2x2 factorial on Qwen3-1.7B (rented 24-80 GB GPU, ~40 GPU-h; needs Shorya's go)
