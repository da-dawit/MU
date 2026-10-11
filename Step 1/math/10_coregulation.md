# math/10 — Emotion from co-regulation: the parent tends the child's body, the child learns to call (ADR-E42)

## 1. Why no emotion emerged (E38–E41, OBS 5.23/5.27), read against the literature

In humans the emotional system is built *inside a dyad*. Infants cannot regulate their own physiology
(allostasis); caregivers regulate it for them, reading the infant's cues, and the infant's brain wires its
interoceptive and emotional predictions around that regulation (Atzil, Gao, Fradkin & Barrett 2018,
*Growing a social brain*, Nat. Hum. Behav.). Co-regulation is moment-to-moment and bodily — touch, feeding,
soothing — and self-regulation matures out of it (Feldman's biobehavioral synchrony). Infant crying is a
graded, fairly honest signal of need whose function is to elicit care (Godfray 1991/1995 honest begging;
human crying as an honest cue of need).

Our parent did none of that. It set *world* parameters once per window from the *average* z of 64
environments. A child's affect at a given moment changed nothing that happened to that child, so nothing
pressured z to express need, and the parent had nothing to learn from reading it (X4: z adds ΔR² ≈ 0;
learned parent = random). **There was no loop: private body state → expression → caregiver action → the
child's body.** That loop is the mechanism the neuroscience names.

## 2. The dyad

Per environment b and step t:
* **Child** (unchanged body, world, affect bottleneck z). Its actor gains a **call** head: c_t ∈ {0,1}
  (silent / cry), sampled with the move (joint log-prob, PPO — as the depth head). The actor sees
  energy and damage only through z (ADR-E19), so a need-dependent call can only arise through z.
  Calling costs energy: extra drain κ_c · c_t (costly signal).
* **Parent** (a separate caregiver while the child is young; later the grown child — math/09). Reads the
  child's call c_t (and the child's age a), never the child's body. Chooses **tend** τ_t ∈ {0,1}
  ~ Bernoulli(π_φ(c_t, a)). Tending acts on the child's body before the next step: energy += κ_f, each
  side's damage −= κ_h (feeding / soothing).
* **Parent's reward** per (b,t): the child's immediate relief minus the cost of care,
      r^P = [D(e,d) − D(e′,d′)] − λ(a) · τ,     D = homeostatic drive (Keramati & Gutkin 2014).
  It is immediate and per environment — the effect of tending env b lands on env b's body now — so the
  O(1/B) credit failure of E38/E39 (math/07 §1) does not arise. REINFORCE over all T·B decisions per update
  with a learned baseline: thousands of samples per update, not 4.

**Care cost rises with age**, λ(a) = λ_0 + (λ_1 − λ_0) a: tending an infant is cheap, an adult expensive.
This is the weaning result of OBS 5.27 turned into a pressure rather than a schedule: the *parent learns*
when to stop, and the child must take over its own regulation.

## 3. Why an honest need signal is an equilibrium here (costly signalling)

Relief from one tending, with D = (1−e)², is B(e) = (1−e)² − (1−e−κ_f)² = κ_f (2(1−e) − κ_f) for
1 − e ≥ κ_f (0 near full: energy caps at 1). **B is increasing in need** because the drive is convex.
A call costs the child C_c(e) ≈ 2(1−e) κ_c c in drive units. Take the two-type case (needy e_h, sated e_l;
the parent tends iff it hears a cry). Crying pays a type iff B(e) > C_c(e). A **separating equilibrium**
(needy cry, sated stay silent, parent tends on cry) exists whenever B(e_l) < C_c(e_l) and B(e_h) > C_c(e_h),
i.e. (dividing by 2(1−e) > 0)

      κ_f (1 − κ_f / (2(1−e_l))) < κ_c < κ_f (1 − κ_f / (2(1−e_h)))

which is non-empty for e_l > e_h (Spence/Zahavi single-crossing, here from the convexity of the drive).

> **Correction (2026-10-12, OBS 5.121).** The window above prices the cry's cost and the tending's benefit separately at
> the same e. Both are paid in energy, so a tended cry nets κ_f − κ_c of energy to every type, and the convex drive
> scales gain and cost alike. To first order a cry pays for every type or for none: no separation from convexity alone.
> Separation needs a benefit that grows with need while the cost does not. On the robot (math/17 §4) the feed is a meal
> eaten to the child's own hunger, f(1 − e). The grid-world results of ADR-E42 stand as measured; only this
> existence argument was wrong.
With κ_f = 0.08 the boundary deficit where crying starts to pay is 1−e* = κ_f² / (2(κ_f − κ_c)); a
hungry child at 1−e_h = 0.5 separates for any κ_c < 0.074. We use κ_c = 0.03 energy per crying step
(3× the resting drain): children with deficit above ≈ 0.064 gain by crying, fuller ones lose — a
separating boundary. The child's own reward includes the relief it receives, so calling is credited by
PPO like any other action. **This is existence, not convergence**: RL dynamics may pool (always cry / never cry). Whether the
honest signal is *found* is the empirical question; the controls below tell pooling from separation.

The parent's side: tending on a cry is optimal iff E[B | cry] > λ(a). As λ(a) rises with age, the parent
stops tending sated-looking calls first and needy calls last — graded weaning, predicted, not scheduled.

## 4. What must emerge, and against what (pre-registered)

Arms (fresh children, one life each; **256 environments per child**, K = 1 — equal experience to plain PPO,
fixing OBS 5.27's confound): `care_learned` (the dyad), `care_blind` (parent tends with the same average
rate but ignores the call), `care_none` (call head exists, nobody listens), `plain_ppo`.

* **E1 Honest distress.** Call rate by need: P(cry | 1−e > 0.5) − P(cry | 1−e < 0.15) > 0 and larger in
  `care_learned` than in `care_blind` / `care_none` (d > 0.8). And the parent's P(tend | cry) −
  P(tend | silent) > 0 — a code both sides invented.
* **E2 Need in the affect.** Decodability of need (1−e, Σd) from z (held-out R²) higher in `care_learned`
  than `care_none`: the caregiving loop sculpts the child's emotional state (Atzil et al.).
* **E3 Valence as a correlate, not a design** (Joffily & Coricelli 2013: valence = −d/dt of free energy;
  Hesp et al. 2021: valence ~ confidence in one's action model). A z direction correlating with
  −Δ(body-model prediction error) and with Δ(policy confidence) beyond a shuffled baseline. Nothing trains
  z toward it; if it appears, it emerged.
* **E4 Internalisation.** Deployed *alone* (no parent, weaned): level ≥ `care_none` and ≥ `plain_ppo` at
  equal experience. Co-regulation must not create dependence; ideally it builds better self-regulation.
* **E5 Generations (math/09).** The grown child becomes the next parent; its tending policy has to read a
  *new* child's calls. Alignment of the child's call code with its parent's reading across generations.

## References
Atzil S., Gao W., Fradkin I., Barrett L.F. (2018) Growing a social brain. *Nat. Hum. Behav.* 2, 624–636.
Feldman R. (2012) Bio-behavioral synchrony: a model for integrating biological and microsocial processes.
Godfray H.C.J. (1991) Signalling of need by offspring to their parents. *Nature* 352; (1995) *Am. Nat.* 146.
Joffily M., Coricelli G. (2013) Emotional valence and the free-energy principle. *PLoS Comput. Biol.* 9.
Hesp C. et al. (2021) Deeply felt affect: the emergence of valence in deep active inference. *Neural Comput.* 33.
Keramati M., Gutkin B. (2014) Homeostatic reinforcement learning. *eLife* 3:e04811.
Seth A.K. (2013) Interoceptive inference, emotion, and the embodied self. *TiCS* 17, 565–573.
Moerland T.M., Broekens J., Jonker C.M. (2018) Emotion in RL agents and robots: a survey. *Mach. Learn.* 107.
Tsubamoto Y., Horii T. (2026) Dynamic representational synchrony through collective predictive coding:
parent–infant homeostatic co-regulation. arXiv:2605.07524 (no RL, no damage/death, no generations — the
closest prior work; ours differs on all three and on emergence of affect).
