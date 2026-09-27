# math/07 — A parent with several children: credit that can see a shared benefit (ADR-E39)

## 1. Why (OBS 5.23)

World shaping teaches strongly (+0.089 deployed, unshaped test world), but the learned parent never
moved from its initial shaping. Its credit was per environment, and shaping helps through the child's
*network*, which all B environments share. Write the test level of env b after a window as

    L_b = f(θ(k_1..k_B), G_b(k_b)) + ε_b

where θ is the shared network (updated by all envs' lessons) and G_b env b's own belief tables. Then
∂L_b/∂k_b = ∂f/∂θ · ∂θ/∂k_b + ∂f/∂G_b · ∂G_b/∂k_b. The first term is the lever's real effect and it is
O(1/B) per env (θ averages B envs' lessons); per-env REINFORCE only sees ∂L_b/∂k_b, so the signal is
1/B of the effect against O(1) noise. With B = 256 it is invisible, which is what we measured.

## 2. Siblings

The parent raises K children per generation (default K = 4), each with its **own network** θ_i and its
own world of B/K environments. Per window it reads sibling i's state x_i = mean over its envs of z (the
child's affect is the only channel, as before) and sets that sibling's shaping k_i (one value for all its
envs). Now ∂θ_i/∂k_i is O(1): each sibling's lesson shapes its own network.

**Reward = learning progress (teacher–student curriculum, Matiisen et al. 2017).** With L_i(w) the mean
level of sibling i over the scored test updates of window w (washout as in math/06 Prop. 3),

    r_i(w) = L_i(w) − L_i(w − 1).

*Telescoping:* Σ_w r_i(w) = L_i(W) − L_i(0), so maximising total progress maximises the final level; the
per-window reward credits *this* lesson rather than the child's whole history, which a level reward
would (a sibling that has been well taught for 20 windows scores high regardless of today's choice).

**Estimator.** Per window, K samples; advantage A_i = (r_i − V(x_i)) standardised across the K siblings.
Siblings share the generation, the clock and the schedule, so common-mode noise (e.g. the curriculum's
entropy schedule moving everyone) cancels in the standardisation — a paired design.
`∇J = E[Σ_i A_i ∇ log π(k_i | x_i)]`, unbiased for any baseline V independent of k_i (math/03 form). The
sender gradient into each sibling's mode module goes through that sibling's own snapshot.

**Noise budget (measured scales, OBS 5.22–5.23).** One sibling's window level: 2 scored rollouts ×
(B/K = 64 envs) × 128 steps; seed-level sd of deployed level ≈ 0.01–0.04. r_i is a difference of two such
estimates. Over 4 gens × 25 windows × 4 siblings = 400 samples the detectable per-lesson effect is ≈
sd/√400 ≈ 1/20 of the per-sample sd. Adequate for the effect sizes of 5.23 only if the per-lesson effect
is not much smaller than a twentieth of the progress noise; the fixed/none arms bracket it.

## 3. Family selection (the dynasty, unchanged in spirit)

At the end of a generation every sibling is evaluated on a held-out world; the best sibling's network
seeds all K children of the next generation (elitist warm start, as before, now with a choice among K).
The parent persists across generations. Nothing is removed: parent, children, dynasty (ADR-E37).

## 4. The fair comparison (reframe)

The searched blind schedule (OBS 5.8–5.9) was found by a cross-entropy search over ~100 full dynasty
runs. A parent that learns, *within one dynasty*, a shaping policy that matches the best constant has
done online what the search did offline at ~100× the compute. So we report both: level vs the best
constant / schedule, and the number of dynasty runs each needed to get there (1 for the parent).

## 5. Arms (math/06 world, uncertainty v2 child, K = 4 siblings × 64 envs)

| arm | shaping per sibling | role |
|---|---|---|
| fam_none | 0 | control |
| fam_fixed_hi | constant hi | best constant from 5.23 |
| fam_fixed_max | constant (0.25, 0.25, 0.9) | is hi the ceiling? |
| fam_sched_down | hi → 0 over the dynasty ("weaning") | development headroom |
| fam_sched_up | 0 → hi | development headroom |
| fam_random | uniform per sibling per window | control |
| fam_learned | parent(z_i), progress reward | **the system** |

Pre-registered: D′ fam_learned ≥ best constant − 1 sd AND > fam_random (d > 0.8). M′ the learned parent's
mean shaping moves away from its initialisation toward the region the fixed arms say is good (it can find
it). G2 (development): if fam_sched_down beats fam_fixed_hi by > 3 sd, the right amount of help depends on
the child's development, which a per-sibling parent can track and a single clock can only approximate.
