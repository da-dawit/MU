# math/08 — Emergent behaviour that basic learning does not show (pre-registered, 2026-09-27)

**Claim under test.** Intelligence *emerges* in the agent (child + body + affect z + parent-shaped
upbringing) — not transmitted, not designed in. Evidence must be behaviour that **plain learning does
not show at matched compute**, measured with **weights frozen**, so nothing seen at test time is gradient
learning.

**Baseline ("basic learning"): `plain_ppo`.** Recurrent PPO in the same flipping world, same updates,
same network sizes: no parent, no shaping, no body-grounded belief tables, no uncertainty input, actor
sees the body directly (no affect bottleneck). It has a GRU memory, so within-life adaptation is not
ruled out by construction: this is a fair, strong baseline, and "does not show" is an empirical claim.

**Systems.** `fam_learned`, `fam_fixed_hi` (parent-raised), `fam_none` (same child, no shaping).

## X1 Adaptation without learning (the rules invert mid-life, weights frozen)

Held-out world, no random flips. 2 rollouts (256 steps) in the normal world, then every environment's
meaning regime is set to inverted (food injures, hazards feed) and 6 more rollouts run. No gradient step.
Per 64-step bin: level L. With L_pre (before), L_e (first 128 steps after), L_l (last 256 steps):

    recovered fraction  ρ = (L_l − L_e) / max(L_pre − L_e, ε)

Conditions: *live* (the agent's own fast state runs: GRU, z, belief tables) and *tables frozen at the
flip* (belief tables stop updating; any recovery must come from the recurrent state and z — the
emergent part, not the designed update rule).
**Amendment (2026-09-27, smoke data only, before any real run):** ρ is ill-posed when the flip barely
hurts (L_pre − L_e ≈ 0 gave ρ = −21.8 in a smoke run). Primary X1 statistic is now the deficit after
adapting, **Δ_late = L_l − L_pre** (0 = fully recovered; higher is better), with the within-life
improvement L_l − L_e reported alongside. The comparison and threshold are unchanged:
**Prediction X1:** Δ_late(fam, frozen tables) > Δ_late(plain) with d > 0.8, 5 seeds. (If only *live* beats plain,
the adaptation is the designed grounding rule, and we say so.)

## X2 Checking after surprise

Same probe. Hazard-step rate = P(step onto an adjacent hazard | a hazard is adjacent), per bin. After the
inversion hazards feed; an agent that *checks* raises this rate early, before the belief tables alone
would. **Prediction X2:** the rise in the first 128 steps after the flip (vs before) is larger for fam
than plain (d > 0.8). Also reported: food-step rate (should fall).

## X3 Calibrated fear from a protected upbringing (idea #1)

From the deployed traces/probes (normal meaning): (a) *hunger-gated risk* = P(approach guarded food |
hungry) − P(… | full); (b) *affective response* = mean ‖z(t+5) − z(t−1)‖ at hazard contacts over the same
at random steps. **Prediction X3:** parent-raised children (fixed_hi, learned) show larger hunger-gated
risk than fam_none and plain (fear that yields to need, not blanket avoidance), with a z response > 1.

## X4 Legible emotion: does the child's z predict how it will learn? (idea #2)

Family runs record, per window and sibling, the mean z and the test level L. Target: next-window
progress r(w+1) = L(w+1) − L(w). Five-fold CV R² of ridge regression from [L(w)] vs from [L(w), z(w)];
ΔR² with a permutation test (z rows shuffled within window). **Prediction X4:** ΔR² > 0 at p < 0.05 in
the parent-raised arms — the affect carries information about the child's learning beyond its current
performance, i.e. something a parent *can* read.

## What would count against

X1 frozen and X2 both at plain's level → the emergent-adaptation claim fails in this world; recovery, if
any, is the designed table update. X4 ΔR² ≈ 0 → z is not legible about learning, and the parent reading z
(E38/E39) has nothing to read.
