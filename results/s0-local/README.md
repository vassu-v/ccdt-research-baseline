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

Averaged by depth, code changes are 5.5-7.6% per block; single linear layers range from 1.5% to 10.9%, and
`mlp.down_proj` is highest (8.7%).

Re-rounding control (`rerounding_control.json`): rounding the start latents with the recovered scales and zero points
would change 6.0% of codes and reproduces 56% of the 7.1% that did change. 99.8% of changes are one step and 99%
are toward the start latent. So many flips are latents near a rounding boundary; 44% are not explained this way.

All three models tie the output layer to the embedding (the start file's `lm_head` equals its embedding), so the
missing `lm_head` in the recovered file is not a difference.

Reading: in weight space, scales alone account for little of the change; most of it is codes moving. Scale changes
can still matter in output space, which S1's swap arms test.

Ambiguity check: 99.92% of groups in both checkpoints use all four levels, which fixes scale and zero point uniquely,
so preferring the start values during reconstruction can affect at most about 0.08% of groups.
