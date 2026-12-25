# Method revision draft (2026-12-25, not yet approved, nothing here has been trained)

## What we saw (one seed, preliminary)
- OnQ's scales and gains on the start's codes: 0 of 100. OnQ's codes with start scales: 37 of 92 (OnQ 53 on the same
  problems). So "train scales and norms only" is unlikely to be enough.
- OnQ changes 7.1% of codes. They sit next to the rounding boundary of the start's latents
  (`results/s0-local/code_change_map.json`): 65% of changes are among the 12.8% of weights within 0.05 code steps of a
  boundary, 83% among the 21% within 0.1. Change rates are similar across modules and depth.

## Revised idea (hypothesis)
Recovery training that learns only the rounding of near-boundary weights (a small fixed candidate set chosen from the
start's latents), plus scales and norms. Compared with full latent training this needs less trainable state.
Rounding-only optimisation is established (AdaRound and successors; not opened in this project), so novelty would have
to come from the on-policy, termination-focused setting and the fixed candidate set. Run a novelty check before any
claim.

## Cheapest test before any training (after the swap comparison is finished)
Two swap arms on the same 200 problems: (a) OnQ's codes only where the start latent is within 0.1 step of a boundary,
(b) OnQ's codes only elsewhere. Go if (a) reaches most of the full codes swap and (b) stays near 0.
Kill if (a) is near 0: the changes then matter jointly or elsewhere.
This uses OnQ as an oracle, so it shows sufficiency of the candidate set, not that training can find the flips.
