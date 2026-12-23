# E1 weight-level part, pair P1 (local CPU run, 2026-12-23)

Parent `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` @ `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`,
child `agentica-org/DeepScaleR-1.5B-Preview` @ `e3f524ce413a296b4d388e7560dd5c82c1c56725`.
Code: `scripts/e1_reversion.py` @ `77eeaa6` (rerun; the first run at `9424c92` compared raw codes, so its
masking and sign columns were wrong; retention numbers are identical). All 196 block linear matrices.
Intervals: `python3 scripts/e1_weight_ci.py <dir>/weights_rows.jsonl` (bootstrap over matrices, 10k).
This is **not** the E1 go/no-go, which needs the logit-space measures on a GPU.
