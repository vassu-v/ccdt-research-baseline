---
name: experiment-design
description: Turn a hypothesis into runs with controls, seeds, sample sizes, and kill/go rules written before running. Use before any GPU run, and when asked how many seeds, samples or problems are enough.
license: MIT
---
# Experiment design (with power)

<!-- Stripped from KalarisLabs/research-agent-skills (MIT, see _licenses/KalarisLabs-LICENSE-for-stripped-skills); rewritten to the core steps for ML-systems research. -->

## Steps
1. **State the hypothesis as a prediction** with a number: "INT4 keeps < 0.9 of the RL delta (cosine)".
2. **Name the rival explanation** and the control that separates it (e.g. noise vs erasure -> matched random-noise control; RL vs any fine-tuning -> SFT child from the same parent).
3. **Unit of replication**: the thing you would rerun (model pair, seed, problem). Tokens are not independent samples.
4. **Power before running**: simulate or compute the minimum detectable effect for your sample size. Rules of thumb: MATH-500 accuracy needs >= 4 samples per problem for about +/-2.4 points; AIME (30 problems) alone is underpowered, so use avg@k over several years.
5. **Kill / go rules, written down first**, with thresholds.
6. **Smallest falsifying run first** (smoke mode, smallest model), then scale.
7. **Pre-register** the plan in topic/EXPERIMENTS.md and commit it before the run.

## Pitfalls to check
Multiple comparisons across many bit widths; picking the best seed; changing the metric after seeing results; comparing methods at different calibration budgets.
