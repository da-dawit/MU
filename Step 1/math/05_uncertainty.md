# math/05 — Belief uncertainty for body-grounded objects (ADR-E24, accepted as ADR-E38 part A)

## 1. Setting

Per environment b and observation plane p ∈ {1..4} (food, hazard, wall, novel) the child holds a
body-grounded belief row `G[p] ∈ R^4` (what touching p did to the body: Δenergy, Δdamage, skin, blocked).
The fixed update (grounding.py) on a contact with p at step t is

    G[p] ← G[p] + η (o_t − G[p]),        o_t = observed outcome.

Rows are updated **only on contact**. This is the defect of OBS 5.5/5.19: a row whose belief makes the
policy avoid p receives no contacts, so a wrong pessimistic belief is never corrected.

## 2. Definition

Two per-row statistics, both updated by the same fixed rule with no learned parameters:

* `a[p]` — steps since the last update of row p (age). Set to 0 on update, +1 every live step.
  Never-touched rows start at `a = ∞`.
* `m[p]` — EMA of the update magnitude on update steps only: `m ← (1−β) m + β ‖o_t − G[p]‖`,
  β = 0.3, m = 0 initially.

With a non-stationarity prior `q` (probability per step that what p does has changed) and a
surprise scale `κ > 0`:

    s[p] = 1 − (1 − q)^{a[p]}                  staleness: P(meaning changed since last check)
    r[p] = m[p] / (m[p] + κ)                    surprise:  recent updates were large
    U[p] = 1 − (1 − s[p]) (1 − r[p])            noisy-OR of the two

Defaults: q = 1/500 (the order of the world's own regime switch rate, a prior the designer states, not
a quantity the agent observes), κ = 0.1, β = 0.3.

## 3. Properties

**P1 (range).** U[p] ∈ [0, 1]. *Proof.* s, r ∈ [0,1) ∪ {1} as q ∈ (0,1), a ≥ 0, m ≥ 0, κ > 0; the
noisy-OR of two numbers in [0,1] is in [0,1]. ∎

**P2 (unknown is maximally uncertain).** A never-touched row has U = 1. *Proof.* a = ∞ ⇒ s = 1 ⇒ U = 1. ∎

**P3 (monotonicity).** U is non-decreasing in a and in m. *Proof.* s is increasing in a (q ∈ (0,1));
r is increasing in m (∂r/∂m = κ/(m+κ)² > 0); U = 1 − (1−s)(1−r) is non-decreasing in each of s, r. ∎

**P4 (consolidation).** If row p is contacted every k steps with outcomes o_t that are constant, then
U[p] → s_k := 1 − (1−q)^{k'} with k' ≤ k. *Proof.* ‖o − G‖ = (1−η)^n ‖o − G_0‖ → 0, so m → 0 and r → 0;
a stays ≤ k. ∎ For k = 50 and q = 1/500, U ≤ 0.095. A well-grounded, frequently checked belief reads near 0.

**P5 (a wrong avoided belief becomes visibly uncertain).** If row p is not contacted after its last
update, U[p] ≥ 1 − (1−q)^a, which exceeds 1/2 after a ≥ ln 2 / −ln(1−q) ≈ 346 steps. So an object the
agent has stopped touching is marked uncertain within about three lives' worth of avoidance, whether or
not its belief is wrong. ∎ *Staleness is not error.* U does not claim the belief is wrong (the agent
cannot know that without contact), only that it has not been checked. That is the correct epistemic
state under a non-stationary world, and it is the information a re-grounding policy needs.

**P6 (no designed curiosity).** U enters only as an input (perception channel and a mode-module
scalar). No term in any loss or reward depends on U. Whether approaching uncertain objects is worth it
is left to PPO on the true drive. *Consequence:* if the policy learns to approach high-U objects it is
because re-grounding increases expected return in this world, not because it was told to (ADR-E02).

## 4. Where it enters

* Perception: one more consequence channel, `Σ_p planes_p · U[p]` (the uncertainty map of the scene).
* Mode module: one more scalar, the mean of U over object planes present in view (0 if none).
* Snapshot / warm start: a and m are saved as env-means with G, so a warm-started child inherits its
  predecessor's confidence along with its beliefs.

## 5. Pre-registered predictions (from ADR-E24)

(a) Under per-env meaning flips (math/06), the uncertainty arm re-grounds faster than the no-uncertainty
arm: higher level in the 1000 steps after a flip. (b) High-U object approach in the first rollout of a
flipped world exceeds the unflipped baseline. (c) z carries U: a linear probe from z to the mean-U scalar
has R² > 0.3, and z shifts at flips (C4 event type "meaning switch").
