# E1 weight-level part, pair P1 (local CPU run, 2026-12-23)

Parent `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` @ `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`,
child `agentica-org/DeepScaleR-1.5B-Preview` @ `e3f524ce413a296b4d388e7560dd5c82c1c56725`.
Code: `scripts/e1_reversion.py` @ `77eeaa6` (rerun; the first run at `9424c92` compared raw codes, so its
masking and sign columns were wrong; retention numbers are identical). All 196 block linear matrices.
Intervals: `python3 scripts/e1_weight_ci.py <dir>/weights_rows.jsonl` (bootstrap over matrices, 10k).
This is **not** the E1 go/no-go, which needs the logit-space measures on a GPU.

## P4 and C1 (same-parent pairs), added 2026-12-23
Parent `Qwen/Qwen2.5-Math-1.5B` @ `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`. P4 child `sail/Qwen2.5-Math-1.5B-Oat-Zero`
@ `a98e477854071157a450e57dd45fd0684b6fa38a` (RL); C1 child `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` @
`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` (SFT distillation). Code: `scripts/e1_reversion.py` in the commit that added A6, float32, CPU.

P1 was rerun later on 2026-12-23 with per-bin values pooled by each bin's own weight; pooled pi is unchanged.
