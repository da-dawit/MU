# math/06 — The parent shapes the child's world (ADR-E38 part B)

## 1. Why the lever changes

OBS 5.10–5.21: for every curriculum knob tried (entropy, lr, γ, η, w_damage) a blind searched schedule
tied or beat every state-reading parent. The headroom analysis (ADR-E25/E30) says why: those knobs' best
values depend on the clock, not on the child. ADR-E37 forbids dropping the parent, so the lever changes.

The new lever is **what the child meets**, chosen per child (per env) from that child's z:

    k = (g_f, g_h, π) ∈ [0, 0.25] × [0, 0.25] × [0, 0.9]
    g_f  per-step probability that a food item is placed in a free cell adjacent to the child
    g_h  per-step probability that a (stationary) hazard is placed adjacent, if the gift slot is free
    π    protection: injury is scaled by (1 − π)

Gifts are ordinary world objects (same plane, same consequences, eaten/touched normally). k = (0,0,0)
is exactly the unshaped world (verified bit-exact, V0 below).

## 2. The world must make the child's state matter: per-env meaning flips

Each env carries a hidden meaning regime k_inv ∈ {0,1}. k_inv = 1 is the `inverted` rule set of
ADR-E33 (food injures, hazards feed). It flips independently per env with probability q_inv per step
(default 1/1500), including during dead time, starting at 0.

**Proposition 1 (a clock cannot know when a child needs help).** Let τ_b be env b's flip times, a
Poisson-like process independent of the global clock t and across envs. Any blind schedule chooses
k(t), the same for all b. For any window [t, t+W], the fraction of envs flipped within the last H steps
is ≈ ρ := 1 − (1 − q_inv)^H, *identical for every t*. Hence a blind schedule faces the same mixture of
"needs help" and "does not" at every t, and its best choice is a constant.

**Proposition 2 (headroom is a gap between an oracle and the best constant).** Suppose shaping level k
gives per-env value B(k) when the env flipped within H steps and −C(k) otherwise (B, C ≥ 0; e.g. hazard
gifts injure in a normal world, protection distorts the hazard row). A blind constant earns
V_blind(k) = ρ B(k) − (1−ρ) C(k). An oracle that shapes only flipped envs earns V_or(k) = ρ B(k). So

    max_k V_or − max_k V_blind ≥ (1 − ρ) C(k*) ,     k* = argmax V_blind,

strictly positive whenever the best constant has a cost in unflipped envs, and bounded above by
max_k ρ B(k) (if shaping helps nobody, nothing can win). *Proof.* V_or(k*) − V_blind(k*) = (1−ρ)C(k*);
max V_or ≥ V_or(k*). ∎ This is measurable before any controller is built: arms `none`, `fixed k`
(a grid), and `oracle` (reads the true time since flip). **Gate G1: oracle − best fixed > 3 × seed sd.**
If G1 fails the lever has no state-dependent headroom and no learned parent can beat a constant
(ADR-E30 discipline); change the lever again, never the architecture (ADR-E37).

## 3. The parent's reward must not be gameable: lesson / test

In ADR-E31 each env's parent reward was that env's own level. With a world lever that is gameable:
gifting food raises the level without teaching anything. So each parent window of W child updates is
split into a **lesson** (first L updates, shaping k active) and a **test** (last W − L updates, k = 0,
gifts removed at the switch). The parent's per-env reward is the mean level over the **test** updates
only.

**Proposition 3 (what the reward can see).** The test-phase level of env b depends on the lesson's k_b
only through (i) the shared child parameters θ and env b's grounding state (G, a, m) — the intended
channel, "what the child learned" — and (ii) carried-over world state at the switch. Gifted objects are
removed at the switch, so (ii) reduces to the child's body (e, d) at the switch. *Bound:* e is capped at
1 and drains ≥ δ = 0.01/step; d heals 0.05/rest step. The carried body state is forgotten within one
life (≤ 100 steps without food), i.e. inside the first test rollout (T = 128). **Gate V4 measures it
directly:** run lesson+test with the child's learning frozen (no PPO step, no grounding update); the
test-level difference between k = k_max and k = 0 is the pure carry-over. Pass: |Δ| < 1/3 of the G1
headroom. If V4 fails, lengthen the test phase, never the reward.

**Proposition 4 (unbiased per-env policy gradient).** With per-env Gaussian actions on the raw knob
vector and per-env reward R_b from the test phase, `∇ E[R] = E[Σ_b (R_b − V(x_b)) ∇ log π(k_b | x_b)]`
for any baseline V independent of k_b. The shared-θ coupling (env b's lesson changes θ, which changes
env b′'s test) adds a term that is independent of k_b in expectation over the other envs' draws only
to first order in 1/B; with B = 256 it is noise, not bias, at the order we measure. (Same construction
as math/03; the sender gradient into z is unchanged.)

## 4. Arms and the decisive comparison

All arms: searched blind schedule for (ent, lr, γ) (ADR-E27), per-env meaning flips on, lesson/test
cadence identical. Only the shaping source differs.

| arm | shaping k | role |
|---|---|---|
| none | 0 | control: the blind-schedule child in the flipping world |
| fixed(k) | constant grid | control: the best a clock can do (Prop. 1) |
| oracle | k* only within H of a true flip | headroom upper bound (Prop. 2), privileged |
| learned | parent(z_b) per env | **the system** |
| random | per-env uniform | control: is it the reading or just the noise? |
| learned − U | parent(z_b), no uncertainty channel | does the child's uncertainty reach z for the parent to read? |

Decisive: learned > best fixed (d > 0.8, 5 seeds) on the deployed level in the flipping world, **and**
learned > random. Mechanism check: learned's shaping is higher in the first H steps after a flip than
otherwise (its knob choice predicts the hidden flip, which it can know only through z).
