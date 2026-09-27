# math/09 — Born, raised, grown up, becomes the parent (ADR-E41)

## 1. The two pillars (Dawit, 2026-09-27)

1. A human-like parent–child relationship across generations: the parent *induces* the child's emotions
   and intelligence; nothing is copied in.
2. The child bumps into and experiences the world with its own body.

**Check of the E39 code against them.** Within a generation pillar 1 holds (the parent reads z, shapes the
world, and its reading trains the child's mode module — math/03). Across generations it did not: every
new child was initialised with the best previous child's weights *and belief tables* (elitist warm start),
i.e. cloned — born knowing what its predecessor learned, never needing to bump into anything — and the
parent was a separate network that had never been a child.

## 2. The generation cycle

For g = 0 … G−1:
* **Birth.** K children with fresh networks and empty belief tables (G_obj = 0, U = 1). The body is the
  only inheritance (architecture, reflex, senses: the "genes").
* **Upbringing.** One life of U updates. Curriculum knobs follow the searched schedule over the child's
  *age* a = u/U (each life replays it), and the parent sees the child's age, not the dynasty clock.
  Lesson → washout → test, progress credit across siblings (math/07).
* **Growing up.** The child with the best held-out level becomes the parent of generation g+1.

**What the parent brings from its own life.** Its belief tables G^P (what things did to *its* body).
Per window it appraises each child's surroundings with that knowledge: over the child's last rollout,
the objects within Manhattan distance 2 of the child, weighted by G^P,

    a_i = mean_t Σ_{cells c near child} Σ_p planes_p(c) · (G^P[p, Δenergy], G^P[p, Δdamage]) ∈ R²,

i.e. "how much food / harm is around my child, as I learned it". The parent's policy reads [z_i, a_i].
It sees the child's situation and the child's expression, never the child's internal beliefs.
Generation 0's parent has lived no life: G^P = 0, a_i = 0.

**Parenting continuity.** The parenting policy network carries over from one parent to the next and keeps
learning while parenting ("we parent as we were parented, and learn by doing"). It is the only thing that
crosses generations besides the grown child's own belief tables; no child ever receives weights.

## 3. Predictions (pre-registered)

**P1 (intelligence induced, not copied).** The mean held-out level of generation-(G−1) children exceeds
generation 0's (paired within seed, d > 0.8), although every generation starts from scratch. The only
routes are the parent's improving policy and its life knowledge.
**P2 (the grown child's life matters).** P1's gain is larger with the appraisal a_i than without it
(`fam_life_noapp`, parenting policy continuous but blind to the parent's own knowledge).
**P3 (no parenting, no gain).** With no shaping (`fam_life_none`), generation G−1 ≈ generation 0
(nothing crosses generations). This is the control that makes P1 meaningful.
**P4 (emotion induced by upbringing).** The sender gradient shapes the child's z toward what its parent
reads. Measured: linear CKA between the child's z and the *parent's own* z when both are run on the
child's trajectories, vs the same child against an unrelated agent of the same generation (another
seed's parent). Prediction: CKA(child, own parent) > CKA(child, unrelated).

The math/08 battery (X1–X4) runs on the deployed child (the best child of the last generation).
