# S0 run on CPU (2026-12-23)
`scripts/s1_run.py` `s0()` on the real public checkpoints: start `BoyuannnZ/w2_1.7` (W2 g128, calibrated) against
`BoyuannnZ/OnQ-Qwen3-1.7B-W2` (recovered). Uploader provenance is unverified. Weight-space only: says nothing yet
about which change carries the accuracy.

| Quantity | Value |
| --- | --- |
| Recovered groups that sit exactly on a 2-bit grid | 100% of 11.0M |
| Zero points unchanged | 100% |
| Codes unchanged | 92.9% |
| Median relative scale change | 5.1% |
| Weight change explained by rescaling the start codes | 5.4% |
| RMSNorm gains | 111 of 113 tensors differ; largest relative change 2.2% |
| Embedding | identical |

Code changes are spread evenly over layers (5.5-7.6%) and highest in `mlp.down_proj` (8.7%).

Reading: in weight space, scales alone account for little of the change; most of it is codes moving. Scale changes
can still matter in output space, which S1's swap arms test.

Ambiguity check: 99.92% of groups in both checkpoints use all four levels, which fixes scale and zero point uniquely,
so preferring the start values during reconstruction can affect at most about 0.08% of groups.
