# math/12 — The foundation: one core configuration, re-established against plain RL (ADR-E44)

## Why

Seven batches added mechanisms before the base was solid (OBS 5.23–5.36). Some produced real results
(honest infant distress, weaning, the affect-lesion effect, caregiver continuity); several did not (every parent
"teacher" lever, social referencing as built, deliberation). And in a stable world plain PPO beat our child by a
wide margin (OBS 5.35) because the affect channel was a crude body sense (OBS 5.36). Nothing built on top of a
foundation that loses to basic learning is convincing. So: fix the foundation, freeze it, re-establish the
positive claims on it, in both worlds, against plain PPO at equal experience.

## The core configuration (frozen)

* **Body and world:** as verified (skin, pain as lost capacity, death), 256 environments per child.
* **Perception:** body-grounded belief tables (ADR-E23). The uncertainty input (math/05) is OFF: over 3 local
  seeds it cost ≈ 0.012 with very tight spread (OBS 5.37) and has shown no benefit anywhere; it stays in the code
  as an untested mechanism to revisit on a solid base.
* **Affect channel z (revised):** interoception still reaches action ONLY through z (ADR-E19 — the thesis
  mechanism), but z is a usable body sense: 8 dimensions with timescales [1, 1, 0.3, 0.3, 0.1, 0.1, 0.03, 0.01]
  (two unfiltered, then a filter bank) and noise 0.05. Measured: this closes most of the z-route's cost
  (OBS 5.36) at no compute cost.
* **Caregiver:** the co-regulation dyad of math/10 (call head, learned caregiver with innate responsiveness,
  care cost rising with age), persisting across generations; children born fresh each generation (math/09).
* **Everything else is off:** no curriculum parent, no world shaping, no siblings, no social referencing, no
  deliberation, no uncertainty input. They are documented negatives (OBS), not part of the system.

## Arms

Two worlds — **stable** (meanings fixed, plus a novel hazard type) and **flipping** (per-child meaning flips,
q = 1/1500) — each with:
`core` (the configuration above), `core_alone` (same child, nobody listens), `plain` (recurrent PPO, sees its body,
no grounding, no call), and in the stable world `core_reset` (caregiver restarts every generation).
Fresh children every generation; the same held-out world for every generation (paired).

## Foundation criteria (pre-registered; F1 is the gate for everything else)

* **F1 Parity with basic learning.** Deployed alone, core ≥ plain − 1 sd (plain's) in BOTH worlds. If F1 fails,
  no other claim is made from this batch; the foundation is fixed again first.
* **F2 Honest distress in infancy.** Early-life P(cry | needy) − P(cry | sated): core > core_alone, d > 0.8.
* **F3 Weaning.** Tending falls with age to near zero (last fifth of life < 0.2 × first fifth).
* **F4 The affect channel is used to adapt.** Poison probe, weights frozen: switching z off reduces within-life
  recovery in core (paired d > 0.8) and not in plain.
* **F5 Frozen-weight recovery vs plain.** Within-life improvement after poisoning, core > plain (d > 0.8); the
  pre-registered deficit (late − before) is reported alongside, whichever way it goes.
* **F6 Caregiver continuity** (stable world). Early-life novel-hazard hits in generations ≥ 1: core < core_reset,
  d > 0.8.
