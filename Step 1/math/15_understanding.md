# math/15 — Does it understand the world as IDEA.md defines it? (ADR-E47)

IDEA.md §1 defines understanding of a world as (a) acting well in variants that keep the rules and change the surface,
(b) detecting when the current way cannot reach the need and changing it, (c) an internal state that predicts
self-relevant consequences before they happen. The thesis adds: emotion must be *used* for understanding — its belief
about hidden conditions, its adaptation when the world changes, its transfer — not only for behaviour.

The ADR-E46 batch (OBS 5.43) showed (c) — one-contact prediction of what a never-seen thing does to the body — and that
emotion helps memory revise beliefs (P4). It did not test (a) or (b), and plain PPO matched our child's recovery from a
*trained-on* kind of change. This battery tests the rest, with **weights frozen** throughout, on the 28 trained
children of the ADR-E46 batch plus one new arm.

## Arms

The seven ADR-E46 arms (checkpoints, no retraining) and one new arm trained here, 4 seeds:
**parallel + sees through memory** (`pem_parallel_both_stable`): the parallel child whose perception receives, besides the
raw planes, memory's predictive means painted onto the grid — what each visible thing would do to its body. This is
pillar 2 (body-grounded perception, ADR-E23) brought back on top of the parallel design: does seeing through one's own
experience make transfer work?

## Tests and predictions (pre-registered 2026-10-01, before any data)

**U1 transfer (§1a).** Same rules, new surface: *recolour* (what food, hazards and walls look like is deranged: food
looks like a hazard, hazards like walls, walls like food — the self keeps its appearance), *relabel* (action ids
permuted), *mirror*. Two visits with beliefs carried over. Statistic: mean life relative to the normal world, visit 1 →
visit 2. Predictions:
- plain PPO collapses on recolour and relabel and does not improve from visit 1 to visit 2 (nothing in it can re-learn
  with weights frozen);
- the parallel child improves from visit 1 to visit 2 (memory re-grounds every appearance after a contact; the action map
  re-grounds the moves): at visit 2, memory live − frozen > 0;
- the child that sees through memory transfers best on recolour (its perception shows what things *do*, not what they
  look like);
- recolour is where the emotion → memory link should matter: the first surprise (a "food" that blocks) should make
  memory doubt the other appearances, so the child re-checks "hazards" that are now food. Link cut → less recovery at
  visit 2 (expected small, as in OBS 5.43).

**U2 a change never met in training.** Stable-trained children meet a hidden inversion (food injures, hazards feed) at a
known time, sham-corrected. Plain PPO's recurrent state never learned this kind of change: predicted recovery ≤ +0.05
beyond sham. The parallel child recovers through memory (memory live − frozen > 0) and beats plain PPO. The link, trained
in a world without flips, has learned only the base rate: no difference predicted between link on and cut.

**U3 stuck → change (§1b).** `fire_cooks`: food appears only next to hazards, so pure avoidance starves. Three visits.
Predicted: the intact child takes the risk when it needs to (approach to hazard-adjacent food, hungry − full > 0); emotion
off removes that need-driven risk-taking (interoception reaches action only through z) and shortens life; memory frozen
keeps it. Plain PPO (body seen directly) keeps it with z off — the contrast that shows the route.

**U4 the hidden-condition belief under lesions.** Correlation of the food belief with the hidden poor-nutrition regime
(B5): ≤ −0.3 for the intact child; memory frozen → 0 (sanity); emotion off → weaker if eating collapses (fewer meals to
learn from); link cut → no change in the stable world.

Each prediction can fail on its own; a failed one is reported as failed.

## Run

`push_ckpts.sh <ip> <port>` (the 28 checkpoints), then
`remote_queue.sh <ip> <port> auto root ~/.ssh/vast_ed25519 igen_q run_queue_und.sh results/und`.
Smoke gate, then 4 training runs and 28 probe jobs in parallel; `report_und.py` writes the verdict.
