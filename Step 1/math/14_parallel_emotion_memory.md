# math/14 — Emotion and memory in parallel (ADR-E46)

## 0. The claim, and what it is not

**Claim (Dawit, 2026-10-01).** Emotion and memory are two systems that run *in parallel* — each reaches action on its
own, and each changes the other. Understanding the world needs both: memory to know what things do, emotion to know
what matters now and when what one knows may no longer be true.

**Not System 1 / System 2.** Dual-system architectures split control by *speed*: a slow vision-language reasoner above a
fast action module (GR00T N1, NVIDIA 2025, arXiv:2503.14734; Helix, Figure AI 2025). That split is already in robotics.
Ours is a split by *function*: what happened (memory) and what it means to my body now (emotion), side by side.

**Why the brain suggests it.** The amygdala and the hippocampus are separable systems: a patient with amygdala damage
learned the facts of a conditioning experiment but showed no conditioned skin-conductance response; a patient with
hippocampal damage showed the response but could not report the facts; a patient with both lesions showed neither
(Bechara et al. 1995). They interact in both directions: the amygdala modulates how strongly experiences are
consolidated in other regions (McGaugh 2004), and the hippocampus shapes amygdala responses through context (Phelps 2004).
Beside slow learning there is a fast memory that learns from single episodes and also trains the slow learner
(complementary learning systems: McClelland et al. 1995; Kumaran et al. 2016); episodic memory is a controller of its
own, most useful early in learning (Lengyel & Dayan 2007).

**Why our data suggest it** (OBS 5.42, one seed, 256 envs). Forcing memory's knowledge to reach action only through the
affect channel z (the serial design) learns from one burn but loses level (−0.345 vs plain PPO −0.267). The same memory
handed to the actor directly keeps plain PPO's level (−0.277) and still learns from one burn (repeat burns 2.5 vs 6.3
with the memory frozen).

## 1. The agent: three learners on three timescales

Per environment b, step t; planes o_t, body b_t (interoception: energy e, damage d; exteroception: skin, warmth).

| system | brain analogue | state | learns | timescale |
|---|---|---|---|---|
| slow learner | cortex / striatum | perception, actor-critic, body model (weights) | PPO, body regression | the whole life |
| **memory M** | hippocampus | per object type p: belief (m_p, v_p), noise r_p, survival S_p | Bayesian change-point rule (§2), no parameters | one contact |
| **emotion E** | amygdala / insula | GRU state h_t, affect z_t (8 dims, filter bank) | only by the actor's use of z (no loss defines z) | steps → moods |

**Routes to action (parallel).** π(a_t | f(o_t), ext(b_t), g_t, z̃_t), where g_t ∈ ℝ^10 is memory's prediction, for each
of the five moves, of what touching the target cell would do to the body (ΔE, ΔD) — the per-move gut of math/13 — read
from memory's predictive means. Memory reaches the actor directly (g_t) and through emotion; interoception (e, d)
reaches the actor ONLY through z (ADR-E19 kept).

**Links.** M → E: the emotion system receives g_t and memory's surprise (prediction error, posterior change probability
Ω_t). E → M: the emotion system's state sets the per-step probability that each memory row's meaning changes (§3).

## 2. Memory: believe the first contact, average the rest, re-learn a changed meaning at once

**Generative model** (per type p; Nassar et al. 2010, 2012; Adams & MacKay 2007). A contact yields
y ∈ ℝ^K (K = 4: ΔE, ΔD, skin, blocked): y = μ_p + ε, ε ~ N(0, diag r_p). The meaning μ_p is constant except that at each
step it may be *redrawn* from the broad prior N(0, v₀ I) ("unknown") with probability q_t.

**Belief.** μ_p ~ N(m_p, diag v_p) after its last contact; S_p = Π_s (1 − q_s) over the steps since then; prior change
probability h_p = 1 − S_p.

**Contact.** Posterior change probability

  Ω = σ( logit h_p + Σ_k [ log N(y_k; 0, v₀ + r_k) − log N(y_k; m_k, v_k + r_k) ] ).

Kalman gains κ_k = v_k/(v_k + r_k) (no change), κ₀ = v₀/(v₀ + r_k) (redrawn). Moment-matched mixture:

  m ← (1 − Ω)(m + κ(y − m)) + Ω κ₀ y,
  v ← (1 − Ω)(1 − κ)v + Ω(1 − κ₀)v₀ + Ω(1 − Ω)(m′ − m″)², floored at v ≥ κ_min r/(1 − κ_min),
  r ← r + β_r(1 − Ω)[(y − m)² + v − r], floored at r_min,
  S_p ← 1.

With v₀ ≫ r, κ₀ ≈ 1 and the effective learning rate is **η = Ω + (1 − Ω)κ** — change-point probability plus
(1 − change-point probability) × relative uncertainty, the form Nassar et al. (2012) show humans approximately follow.

**Three regimes** (v₀ = 1, r₀ = 0.01, r_min = 0.0025, κ_min = 0.1; numbers computed, `Step 1/step1/agent/grounding.py`):

* *First contact.* v = v₀, κ = 0.990: one contact is believed. The old memory (fixed η = 0.3 from "unknown") holds
  30 % of a contact after one, 51 % after two; the bias-corrected one (math/13 §2b) is exact after one but then keeps
  a rate of ≥ 0.3.
* *Consistent contacts.* v_n = 1/(1/v₀ + n/r) so κ_n = 0.99, 0.50, 0.33, 0.25, 0.20, … (a running mean) until the floor
  κ_min = 0.1. Within-type variability is learned: food's energy varies with the nutrition regime and guarding
  (0.08–0.48), so its r settles near 0.017 (sd 0.13) and a guarded meal is not mistaken for a change.
* *A changed meaning.* With r at its floor the predictive sd is 0.053. Per-channel log-likelihood ratios (nats):

| contact (belief → outcome) | ΔE | ΔD | skin | blocked | total | Ω at h = 10⁻⁶ | Ω at h = 0.005 |
|---|---|---|---|---|---|---|---|
| hazard now feeds (−0.02, 0.34, 1, 1 → 0.23, 0, 1, 1) | +8.3 | +17.9 | −3.4 | −3.4 | **+19.3** | 0.996 | 1.000 |
| food now injures (0.15, 0, 0.3, 0 → −0.02, 0.34, 1, 0) | −1.2 | +17.8 | +84.8 | −2.9 | **+98.4** | 1.000 | 1.000 |
| guarded meal, noise (0.15 → 0.48 energy) | +0.8 | −2.9 | −3.0 | −2.9 | **−8.1** | 0.000 | 0.000 |
| fragility shift (damage 0.34 → 0.595) | −2.9 | +8.6 | −3.4 | −3.4 | **−1.2** | 0.000 | 0.001 |

  A meaning flip is re-learned in **one** contact (unit test: food now injures → belief ΔD 0.339 of 0.34; hazard now
  feeds → ΔE +0.229 of 0.23, ΔD 0.000), where the old memory needs ⌈ln 0.1/ln 0.7⌉ = 7 contacts to come within 10 %.
  Noise and regime shifts are averaged, not believed.

## 3. Emotion tells memory when the world may have changed (E → M)

**Why memory needs it.** In the flip world one hidden switch inverts food and hazards *together*. A memory that detects
change only per type re-learns food at the first poisoned bite, but still believes hazards hurt — so it avoids them,
never touches one, and never learns they now feed: the self-confirming pessimism measured in OBS 5.5 (ADR-E24; the
`inverted` world, survival 0.45). A Bayesian agent that knows changes are shared would, after one surprise, raise the
change probability of *every* type before touching it. Whether changes are shared is a fact about the world that must be
**learned** (in the stable world's latent regimes, nutrition and fragility switch independently).

**Why emotion is where it lives.** One state per agent that receives every surprise: the affective state is the natural
carrier of "something in my world just changed" — emotion as the interrupt that reprioritises (Simon 1967); unexpected
uncertainty signalled by noradrenaline resets beliefs (Yu & Dayan 2005, a model); humans raise their learning rate when
the world is volatile (Behrens et al. 2007), and anxious people adapt it less well in aversive settings (Browning et al.
2015); mood tracks the momentum of recent outcomes (Eldar et al. 2016).

**Mechanism.** The per-step change probability of row p is a readout of the emotion system's state:

  q_{t,p} = σ(w_p · x_t + b_p),  x_t = [h_t, z_t] (stop-gradient),

and S_p decays by (1 − q_{t,p}) every step. The readout is fitted by EM: at every contact with row p after Δt steps,
memory's own posterior Ω is the target for the prior it implied, h = 1 − (1 − q_{t,p})^Δt (the readout at the contact,
a local approximation):

  L_EM = − Σ_contacts [ Ω log h + (1 − Ω) log(1 − h) ],

the M-step for a hazard rate. The emotion system is not trained by this loss: memory *reads* emotion, it does not
shape it (ADR-E02, "no loss defines z"). If x carries no information about change, the fit returns the base rate —
the same as a fixed-q memory (`parallel_fixedq`). Synthetic check: when change follows an "alarmed" state 5 % of the
time, the fit reaches P(change over 20 steps | alarmed) = 0.98 vs 0.006 when calm within one life (150 updates).

**Doubt.** Perception and the gut read the predictive mean S_p m_p: a belief the emotion system doubts is felt as less
certain, shrunk toward "unknown", so an avoided belief can be re-checked. A doubted hazard feels less dangerous; a
doubted food less nourishing.

## 4. What is designed and what is not

Designed: the memory's statistics (a Bayesian observer of what contacts do to the body), the wiring of the routes and
links, and the EM fit of the readout. Not designed: what any feeling means, what z encodes, whether the actor uses
memory or emotion, and whether emotion carries "the world changed" — all learned from reward and experience. No value
is written anywhere: nothing says damage is bad or energy good.

## 5. Predictions (pre-registered before the box batch, 2026-10-01)

Batch `run_queue_pem.sh`: stable world (novel hazard held out) and flip world (hidden meaning flips, 1/1500 per step);
one life each at 256 envs; 4 seeds per arm. Arms: plain PPO; plain + memory handed directly (body seen directly);
**parallel**; parallel with the link cut in training (`fixedq`); serial (memory only through emotion).

* **P1 parity.** Parallel is non-inferior to plain PPO in each world: one-sided 90 % Welch lower bound of the level
  difference > −0.02.
* **P2 one burn (memory).** A never-seen hazard, weights frozen: repeat contacts after the first are fewer with memory
  live than frozen — for every arm with memory; equal for plain PPO (it has none).
* **P3 double dissociation** (the Bechara 1995 pattern, in an agent; parallel child, weights frozen):
  memory frozen → P2 lost, body-state behaviour kept (rest when injured − rest when healthy; step to food when hungry −
  when sated); z zeroed → body-state behaviour lost, most of P2 kept (knowledge without feeling); both → both lost.
* **P4 emotion tells memory** (flip-world parallel child, weights frozen, an inversion at a known time,
  sham-corrected): late recovery and the rate of stepping onto the now-feeding hazards are higher with the link than
  with it cut at test (`live_emoff`) or with the whole affect channel off (`live_zlesion`), and than the arm trained
  without the link. **P4b over-generalised doubt:** after a poison onset (only food changes), the link raises hazard
  contacts — the price of a learned belief that changes are shared, as anxiety generalises.
* **P5 plain cannot.** Plain PPO with frozen weights shows no P2 and no recovery beyond its sham.

Each prediction can fail separately; a failed P3 or P4 is reported as such.

**Outcome (2026-10-01, OBS 5.43).** P1 PASS (both worlds), P2 PASS, P3 PASS (both worlds, 4/4 seeds), P4 PASS within the
agent (+0.044, t = 8.2; an agent trained without the link recovers +0.301 vs +0.311), P4b PASS (+0.031, t = 6.7), P5 half
(plain PPO trained with flips recovers as well through recurrence; it cannot learn from one burn).

## References (verified 2026-10-01, docs/REFERENCES.md)
Bechara A., Tranel D., Damasio H., Adolphs R., Rockland C., Damasio A.R. (1995) Science 269:1115–1118. · McGaugh J.L.
(2004) Annu Rev Neurosci 27:1–28. · Phelps E.A. (2004) Curr Opin Neurobiol 14:198–202. · McClelland J.L., McNaughton
B.L., O'Reilly R.C. (1995) Psychol Rev 102:419–457. · Kumaran D., Hassabis D., McClelland J.L. (2016) Trends Cogn Sci
20:512–534. · Lengyel M., Dayan P. (2007) NeurIPS 20:889–896. · Nassar M.R., Wilson R.C., Heasly B., Gold J.I. (2010)
J Neurosci 30:12366–12378; Nassar M.R. et al. (2012) Nat Neurosci 15:1040–1046. · Adams R.P., MacKay D.J.C. (2007)
arXiv:0710.3742. · Behrens T.E.J. et al. (2007) Nat Neurosci 10:1214–1221. · Yu A.J., Dayan P. (2005) Neuron 46:681–692.
· Browning M. et al. (2015) Nat Neurosci 18:590–596. · Eldar E., Rutledge R.B., Dolan R.J., Niv Y. (2016) Trends Cogn
Sci 20:15–24. · Simon H.A. (1967) Psychol Rev 74:29–39. · NVIDIA (2025) GR00T N1, arXiv:2503.14734. · Figure AI (2025)
Helix, figure.ai/news/helix.
