# math/11 — Social referencing: the child understands the world through its parent's emotion (ADR-E43)

## 1. The gap after E42 (OBS 5.30)

Emotion emerged from being raised (honest infant distress, weaning), and the affect channel is what the agent
uses to adapt when its world changes (frozen-weight recovery from poison, lost when z is lesioned). But the
adaptation came from the child's architecture, not from the caregiver: the no-listener child had it too.
The thesis asks that emotion help the child *understand the world*, and pillar 1 asks that the parent help
induce that understanding. Nothing yet connects the two.

## 2. What development says

By 12 months infants look to a caregiver's face in ambiguous situations and act on the emotion they see: on the
visual cliff, most cross when the mother shows joy and most do not when she shows fear (Sorce, Emde, Campos &
Klinnert 1985, *Developmental Psychology* 21, 195–200). This is social referencing: the meaning of a novel or
ambiguous thing is learned through another's emotional reaction to it, before or instead of touching it.

## 3. The mechanism (nothing emotional designed; everything read through the child's own affect)

* **The parent reacts with its own emotion.** The parent of generation g+1 is the grown child of generation
  g (math/09). While raising, it watches each child's scene with *its own* perception, belief tables and mode
  module — the networks its own life trained — as if it stood there with a healthy body. Its affect z^P_t
  is its genuine reaction to what surrounds the child. Nothing is computed to be "fear": z^P is whatever the
  parent's own development made of such scenes.
* **The child perceives it through its own emotional system.** z^P_t enters the child's mode module as an
  extra input (like interoception, not like vision), so it can shape the child's action only by first
  shaping the child's own affect z_t. Whether and how to use it is learned by PPO from consequences.
* **Generation 0 has no grown parent:** its "parent" expression is zero. So the first generation must learn
  everything by bumping into things; later generations can also learn by referencing.

## 4. Why this can transmit understanding without copying anything

Let a hazard-like object o carry expected harm h(o), known to the parent from its life (its tables and
networks encode it) and unknown to a fresh child. The child's policy can condition on z^P, and z^P is
correlated with h(o) near o whenever the parent's mode module responds to o. PPO then credits "avoid when z^P
looks like it looks near harmful things" after the child's own contacts — a *conditional* association that
generalises to any object the parent reacts to, including ones this child has never touched. Nothing about o
is written into the child; the association is the child's own learning. (If the parent's z^P is
uninformative about h, the input is noise and PPO learns to ignore it — the control below.)

## 5. Tests (pre-registered)

Arms: `ref_parent` (co-regulation + social referencing), `ref_shuffled` (the child receives some *other*
env's parent expression: same marginal, no relation to its scene), `care_learned` (E42, no referencing),
`plain_ppo`. Fresh children, 256 envs, 4 generations.

* **S1 Generational gain (pillar 1, finally testable).** Children of later generations — whose parents have
  lived — outperform generation 0 held-out (paired within seed, d > 0.8), more than in `ref_shuffled` and
  `care_learned`.
* **S2 Understanding a change through the parent.** The poison probe with the parent watching (its
  expression available) vs alone: within-life recovery larger with the parent's expression, and the child
  steps onto the poisoned food less (food-stepping falls more). Control: shuffled expression.
* **S3 It passes through the child's emotion.** Lesion the child's z during S2: the benefit of the parent's
  expression disappears (the parent's emotion reaches action only via the child's own affect).
* **S4 Internalisation.** Deployed alone, `ref_parent` ≥ `care_learned` (referencing did not create
  dependence on the cue).

## References
Sorce J.F., Emde R.N., Campos J.J., Klinnert M.D. (1985). Maternal emotional signaling: its effect on the
visual cliff behavior of 1-year-olds. *Developmental Psychology* 21(1), 195–200.
Feinman S. (1982). Social referencing in infancy. *Merrill-Palmer Quarterly* 28, 445–470.
(With math/09, math/10 and docs/REFERENCES.md.)
