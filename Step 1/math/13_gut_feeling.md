# math/13 — A developed gut feeling (ADR-E45)

## 1. What IDEA.md asks for, and what the agent has

IDEA.md §0: emotions are "a gut feeling before an action, a mood that carries across actions, a stuck feeling that
triggers the jump". §1(c): understanding includes "an internal state that predicts self-relevant consequences before
they happen". §4.3: the body model is "the gut feeling before an action".

Measured (OBS 5.32–5.33): a fully grown agent's gut — its body model queried for every action — predicts danger next to
it with held-out R² ≈ 0, while the SAME agent's body-grounded belief tables know that touching a hazard costs 0.42 damage.
The knowledge exists (learned in one contact) but never becomes a feeling before an action; it reaches the agent only
as consequence channels in an image the perception network must decode. This is the situation Bechara, Damasio, Tranel &
Damasio (1997, Science 275:1293) describe in patients: "without the help of such biases, overt knowledge may be
insufficient to ensure advantageous behavior". Healthy people instead develop anticipatory bodily responses to risky
options before they can say why (the somatic marker hypothesis, Damasio 1994).

Why the body model stays undeveloped: harmful contacts are rare (≈ 1 % of steps) and avoided once learned, so a
regression model trained on all transitions predicts the mean — no harm — almost everywhere.

## 2. The developed gut: two systems, as in brains

For the child in environment b at step t and each intent a ∈ {stay, up, down, left, right} with canonical displacement
δ_a, let c_a be the cell the intent aims at. The **fast gut** is what the child's own one-contact memory says touching
what is there would do to its body:

    g^fast_t(a) = Σ_{p ≥ 1} planes_p(c_a) · (G_obj[b, p, ΔE], G_obj[b, p, ΔD])        (0 if c_a is empty or off-grid)

G_obj is the body-grounded belief table (ADR-E23): updated at every contact with the outcome that contact actually had.
One contact with something that hurts is enough to make every future approach to that kind of thing *feel* harmful —
the one-trial fear learning of the amygdala, as against the slow cortical learning of the body model. The **slow gut**
is the existing body model's per-action prediction g^slow_t(a) (IDEA §4.3). Both enter the mode module (the emotion
system): [f, b, g^slow, g^fast] → GRU → z. The actor still reaches the body and the gut ONLY through z (ADR-E19): the gut
feeling guides action by first becoming part of the affective state.

**What is and is not designed.** The fast gut is a memory readout, like perception; its content is entirely the
child's own experience. Nothing tells the agent that harm is bad, what to do with the feeling, or how z should encode it.
Whether the agent learns to use it is decided by reward alone.

## 2b. One contact must be remembered as one contact (amended 2026-09-30, before any box data)

The belief table is an exponential average started at 0 ("unknown until touched"): after n identical contacts with
outcome x a row holds (1 − (1 − η)^n)·x. With η = 0.3, ONE burn is remembered as 30 % of itself, so after one contact
the fast gut says "a mild warmth", not "this burns". Unit test (`Grounding.update`): four contacts with an unknown
blocking object whose true ΔD is 0.5 leave the row at 0.15, 0.255, 0.255, 0.255 — two bumps into a not-yet-known
blocker bent the action map (the non-movement was credited to the action), so later contacts were attributed to the
agent's own cell and never reached the row.

`first_full` stores the bias-corrected average instead (Kingma & Ba 2015, the correction in Adam): at the row's n-th
update the step is η / (1 − (1 − η)^n). The first contact is believed fully (the same test reads 0.5 after one contact),
the next few are averaged, the rate settles to η, and an untouched row stays 0. A blocker known after one bump also
protects the action map. One-trial learning of what hurts is the biological norm (conditioned taste aversion after a
single pairing, Garcia & Koelling 1966). This corrects the statistics of the memory; it adds no value judgement.

## 3. Predictions (pre-registered)

Diagnostic batch, stable world without the novel hazard during training, one life each at 256 environments.

* **G1 floor.** Our child with the developed gut is non-inferior to plain PPO (δ 0.02, one-sided 90 %). The gut is
  action-aligned knowledge; it should also shrink the scaling gap found in OBS 5.40.
* **G2 learning speed.** Level after 10 %, 25 % and 50 % of training is higher with the developed gut than without it,
  and than plain PPO — emotion-driven learning should be faster early, where one-contact knowledge matters most.
* **G3 burned once (the crux).** A hazard type NEVER seen in training appears; weights frozen. Statistic: the rate of
  stepping onto that object when it is adjacent AFTER the first contact with it, compared with the SAME agent in the same
  world and random numbers whose one-contact memory is frozen (the counterfactual that cannot learn from the burn):
  drop = after(frozen) − after(live). Predicted: a large drop for the developed-gut child; ≈ 0 for plain PPO (no fast
  memory, by construction); with z switched off the after-rate rises toward the frozen one (the feeling reaches action
  through the emotion system). *Amended before any real data (2026-09-30):* the original "before vs after the first
  contact" statistic is 0 before the first contact by construction (stepping onto it IS the first contact), found in the
  dry run.
* **G4 information vs emotion route.** Control: plain PPO given the same fast gut DIRECTLY in its actor. If our child
  matches it, the emotion route costs nothing; if it beats it on G3/transfer, the emotion route adds understanding.
* **G5 memory (added with §2b).** Grounded perception with the bias-corrected memory vs the same arm with the old
  memory (`diag_ground` vs `diag_ground_ema`). Predicted: higher level and a larger G3 drop with first_full. Every other
  arm with belief tables uses first_full, so G1–G4 compare arms with the same memory rule.

## References
Bechara A., Damasio H., Tranel D., Damasio A.R. (1997) Deciding advantageously before knowing the advantageous strategy.
*Science* 275, 1293–1295. Damasio A. (1994) *Descartes' Error*. Kingma D.P., Ba J. (2015) Adam: a method for stochastic
optimization. ICLR (arXiv:1412.6980). Garcia J., Koelling R.A. (1966) Relation of cue to consequence in avoidance
learning. *Psychonomic Science* 4, 123–124. (docs/REFERENCES.md)
