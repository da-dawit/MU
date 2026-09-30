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

## Amendments before launch (2026-09-30, after the six-lens pre-box review; OBS 5.38/5.39)

* **Caregiver:** per-life-stage policy (5 age bins × cry/silent, each starting at the innate prior; learning rate
  0.05). The previous caregiver (one shared network with a scalar age input) stopped answering infants after
  generation 0 in 21/21 seeds (early P(tend|cry) 0.76 → 0.02). Local check (1 seed, short lives): 0.79 / 0.68 / 0.61
  across generations, weaning 0.53 → 0.19 → 0.05, honest crying in every generation.
* **Plain PPO lives ONE life**, deployed as is (it used to deploy the best of 4 independent lives while core deploys
  its last life only). Equal experience per deployed learner; the only thing in core that learns across generations
  is the 10-entry caregiver table.
* **Probe:** every poison condition has a sham twin (nothing changes) and every condition starts from the same random
  numbers; the old windowed "recovery" was mostly the synchronized death/rebirth transient (OBS 5.38).
* **Scope, stated plainly:** in this core the caregiver is a separate learner with an innate prior. It was never a
  child. "The grown child becomes the caregiver" (pillar 1, math/09) is NOT tested here; it is deferred until F1 passes.

## Arms and seeds (60 runs, queue order = stable-world F1 arms first)

core_stable ×10, plain_stable ×14 (one life), core_alone_stable ×5, core_reset_stable ×5, core_flip ×7,
core_alone_flip ×5, plain_flip ×14 (one life). Fresh children every generation; the same held-out world every
generation (paired). The two worlds differ in two ways (meaning flips; the novel hazard only in stable), so
cross-world differences are not interpreted.

## Criteria (exactly what `scripts/report_core.py` computes)

* **M0 manipulation check** — in every generation ≥ 1: early-life (first 30 % of life) P(tend | cry) ≥ 0.5 × its
  generation-0 value AND ≥ 0.3, and P(tend | cry) − P(tend | silent) ≥ 0.2. If M0 fails, F2/F3/F6 read "no lineage
  caregiving" and are not scored.
* **F1 non-inferiority (the gate)** — level = deployed traces, steps 256–1024 (after the synchronized-reset
  transient); one-sided 90 % Welch lower bound of (core − plain) > −δ, δ_stable = 0.02, δ_flip = 0.01. Reported as
  "non-inferior within δ", never "parity". **Batch gate:** unless F1 passes in BOTH worlds, F2–F6 are NOT CLAIMABLE
  anywhere. Diagnostic (pre-registered): the same test for core_alone vs plain — core fails but alone passes ⇒
  care-induced dependence, not an architecture failure. **Stop rule on the box:** once core_stable (10) and
  plain_stable (14) are complete, F1-stable is computed; if it fails the queue stops.
* **F2 honest infant distress** — generations ≥ 1: early-life P(cry | energy deficit > 0.5) − P(cry | deficit < 0.15),
  core vs core_alone, d > 0.8 (bootstrap CI printed). Generation 0 (innate-prior generation) shown separately; the
  injury split (hurt − unhurt) is reported to tell a need signal from a fuel gauge.
* **F3** checks that the cost pressure works (not a thesis claim): in every generation ≥ 1, first-fifth tending ≥ 0.3
  and last-fifth < 0.2 × first-fifth.
* **F4 (primary thesis test)** — within core, paired over seeds: [(poison − sham)_z intact − (poison − sham)_z off],
  with the statistic mean(level bins 12–15) − mean(bins 4–7) (256-step windows); dz > 0.8. The lesion's cost before the
  switch and food-stepping (poison − sham) are reported. Plain is shown as a reference (zeroing its z removes memory,
  not its body route), not as a control.
* **F5** — (poison − sham) with frozen weights AND frozen belief tables, core vs plain, d > 0.8.
* **F6 (two-sided)** — core vs core_reset, generations ≥ 1: novel-hazard hits PER CONTACT in early life; raw hits and
  all contacts alongside; scored only if the caregiver-free B4 novel_first3 probe agrees in direction.
* **F8 (descriptive, two-sided)** — core vs core_alone, last generation: deployed level, learning-curve AUC, need/damage
  decodable from z. A negative sign means dependence.
F2–F6 are separate replications with no family-wise claim; F4 is the primary thesis test; d comes with a bootstrap
95 % CI. Honest expectation (review): F4/F5 may well be null and F1 carries a real dependence risk; the point of this
batch is to report those cleanly.
