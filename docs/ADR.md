# Architecture Decision Records (ADR) — IGEN emergent-affect line

New numbering (E01..) because this is a new line of work, not a patch on
`igen_ppo/docs/ADR.md`. Each record: decision, alternatives weighed, why.
When a decision changes, add a new record and mark the old one superseded;
do not delete history.

Session that produced E01–E10: 2026-09-21 ideation.

---

## ADR-E01 — The goal is world understanding, not a better score per generation

**Decision.** The next version of IGEN targets an agent that understands the
world it acts in, with emotion-like internal states as part of the mechanism.
Score on a fixed game is a regression check, not the objective.

**Alternatives.** Keep tuning the 5-knob curriculum parent until the learned
parent reliably beats the random parent.

**Why.** The `igen_ppo` results (see OBS §2) show the learned parent ties the
random parent on Breakout at n=10 and loses to the heuristic on Asterix. Even
if that were won, the line ends at "better hyperparameter scheduler." Dawit's
stated aim is understanding.

---

## ADR-E02 — Emotions emerge; they are not designed in

**Decision.** No hand-coded appraisal formulas (no "surprise = prediction
error" channel, no "frustration = blocked goal" channel). We design the *slot*
(a low-dimensional internal state, E03) and the *pressures* (E04) and let the
content be learned. After training we analyze what appeared against criteria
pre-registered in FDR §5.

**Alternatives.** World-model-grounded appraisal signals (surprise, learning
progress, competence) computed by formula. Proposed 2026-09-21 and rejected
by Dawit as "forcing emotions in."

**Why.** Dawit's requirement, and principled: biology built the slot and the
pressures; the content is constructed by experience (Barrett's constructed
emotion). Hand-coded semantics would make the result a definition, not a
finding.

---

## ADR-E03 — The affect channel becomes a learned bottleneck message `z`

**Decision.** Replace the 8 hand-computed signals (`igen_ppo/.../affective/state.py`)
with a learned vector `z` the child produces from its own recurrent state.
`z` is ~4-dim, continuous, slow-updated (EMA-style), noise-injected before it
is read, conditions the child's own policy, and is the *only* thing the parent
reads. It is trained end-to-end by the cooperative objective (extrinsic return
under the pressures), with no auxiliary "emotion" loss.

**Alternatives.** A small discrete vocabulary (more interpretable; closer to a
later language link; harder to train through the REINFORCE parent). Deferred
to an ablation, not the default.

**Why.** The child-to-parent bottleneck is IGEN's unique asset. Emergent-
communication results show compressed, informative protocols appear under
exactly this pressure. Continuous + noise trains reliably with the existing
REINFORCE-with-baseline parent.

---

## ADR-E04 — Four pressures, each ablatable by a config flag

**Decision.** The child lives under:
1. **Vulnerability** — internal homeostatic variables (energy, damage) that
   drive reward and can end the life.
2. **Bounded compute** — thinking (planning steps) costs; the world does not
   wait.
3. **Hidden persistent regimes** — the world switches between phases that
   last (scarce/plentiful, safe/dangerous), unobserved.
4. **Communication bottleneck** — `z` is small and noisy (E03).

**Alternatives.** Add one pressure at a time in separate projects.

**Why.** These are the conditions under which emotion-like states are
functionally useful. An unbounded agent with perfect information has no use
for feelings, so nothing should emerge without them. The ablation in which
nothing emerges is as important as the positive result.

---

## ADR-E05 — The child has a small latent world model

**Decision.** The child includes a learned latent dynamics model (small
RSSM-style, or an ensemble next-latent predictor). It is the thing that can be
surprised. `z` may gate planning depth. The world model is *not* used to
define affect (E02).

**Alternatives.** Model-free RNN only. Cheaper; mood-like state can still
emerge from nonstationarity, but there is no surprise for it to act on.

**Why.** Understanding for action needs both a model and a valuation that
says what to model. Emotions decide what the model works on.

---

## ADR-E06 — Keep the parent and dynasty; keep MinAtar as a continuity benchmark

**Decision.** Reuse `igen_ppo`'s `ParentLearned` (GRU), REINFORCE with learned
baseline, parent elitism, and `run_dynasty`, changing only the parent's input
(`z` instead of the affect vector). Keep Breakout/Asterix runs as a regression
check (FDR S5).

**Why.** Fewest new moving parts. The first result can then be attributed to
the bottleneck and the pressures, not to a rewritten trainer.

---

## ADR-E07 — A purpose-built small world, not only MinAtar

**Decision.** Build a torch-batched grid world (~10x10) with objects, hazards,
energy sources, and hidden regime switches, so vulnerability and regimes exist
natively. MinAtar stays for regression only.

**Why.** "Understanding the world" needs a world with structure to understand
and a stake in it. MinAtar cannot supply either without hacks.

---

## ADR-E08 — Pre-registered emergence criteria and interventions

**Decision.** The criteria (FDR §5) and the clamp/lesion interventions are
written and thresholded before any sweep. Post-hoc "unit 3 is fear" stories
are not admissible unless they pass the pre-registered tests.

**Why.** Emergent results are seductive and easy to over-read. This is the
same discipline as the finite-difference gate in `igen_ppo` (ADR-004 there).

---

## ADR-E09 — Compute: develop locally, sweep on Vast.ai

**Decision.** Local Apple Silicon Mac (CPU; MPS for convnets where it helps;
float64 numerical checks on CPU) for building and smoke tests. Multi-seed
pressure ablations on rented Vast.ai GPUs. Python from conda env `ml`.

**Why.** Dawit no longer owns a GPU; rentals are fine for sweeps; local
turnaround matters for iteration.

---

## ADR-E10 — Emotions are for action, not only empathy

**Decision.** Success is judged by whether the emergent state improves
behavior under the pressures (survival, return, adaptation after regime
change) and, later, by transfer to embodied control with fragility and fatigue
(manipulation). Human-likeness and empathy are not target metrics.

**Why.** Dawit's framing: emotions are a crucial part of understanding the
world and acting well, for robots as much as for people.

---

## ADR-E11 — Emotions as internalized parenting; the child models itself, not the world

**Decision.** Working hypothesis for the whole line: an emotion is a low-dimensional,
slow, global mode signal, and the parent's curriculum is the same thing applied from
outside. The dynasty is the mechanism by which external regulation becomes internal.
Consequently the child has **no reconstruction-style world model** (no predict-and-
subtract on observations or latents). It has (a) a body model: effect of action on its
own interoceptive variables, learned by regression on those variables; (b) a map:
reachability as successor features, learned by temporal difference; (c) a mode module
producing `z` and the reward weights over the map. `z` modulates; it predicts nothing.

**Alternatives.** Latent world model with next-latent prediction (RSSM/JEPA-style).
Rejected by Dawit 2026-09-21 as mainstream and as modeling everything equally.

**Why.** Understanding for action is body-relative (GEB isomorphism with the body as
source domain). Modeling the self is cheap and always relevant; modeling pixels is
expensive and mostly irrelevant. Reward-weight modulation over successor features gives
one-move global re-valuation, the signature of emotion. Testable: in later generations,
delay/noise/withdraw the parent and ask whether `z` predicts what the parent would have
said (internalization).

---

## ADR-E12 — Fixed parameter budget; GEB out-of-distribution protocol

**Decision.** The child's parameter count is fixed (~1M) for the whole project. Gains
must come from structure, inheritance across generations, curriculum, and reuse by
analogy. Scaling is not an allowed move. Evaluation includes two held-out families:
**isomorphic variants** (same rules, new surface: recolored planes, permuted actions,
mirrored grid) testing transfer by mapping onto the body, and **MU-variants** (rules
changed so the old strategy provably cannot reach food) testing detection of
impossibility and level change. Primary measurement: does `z` shift before behavior
changes.

**Alternatives.** Report only in-distribution return; allow model growth when stuck.

**Why.** Dawit's second GEB argument: human-level understanding without astronomical
compute. Efficiency in brains comes from inheritance, embodiment, affect-gated compute,
and analogy, not parameter count. The protocol operationalizes Hofstadter's two
capabilities: recognizing isomorphism and jumping out of the system.

---

## ADR-E13 — Modular architecture of small networks, defined by function and timescale

**Decision.** The child is several small networks (MLP/GRU scale), each a *slot* with an
objective, a timescale, a learning rule, and a narrow interface; what each represents is
learned. Milestone-1 modules: perception, body model, mode (`z`), actor. Added later:
map (successor features), deliberation (imagined rollouts over the map, gated by mode),
and the parent's representation-change action (the jump). Every module must earn its
place by a lesion ablation: remove or merge it and a named capability must die, or it
is cut. Brain analogies are for function only; anatomy is not replicated.

**Alternatives.** One monolithic recurrent network. Cheaper to build; entangles
timescales and learning rules; nothing can be lesioned.

**Why.** Different timescales and learning rules stop one gradient from rewriting
another module; narrow interfaces force compression; the expensive module runs only
when the mode module asks. Ablation-per-module is the neuropsychological method and
gives an emergence test for each module, not just for `z`. Target is understanding of
the world and intelligence with emotions as mechanism; empathy is not a target.

---

## ADR-E14 — The agent has a body: skin, nociception, mortality that costs the dynasty

**Decision.** We design the body, not the feelings. The child has a virtual body with
localized sensing: K perimeter contact sensors ("skin") reporting contact type and
intensity, a graded hazard-proximity channel ("warmth") so anticipation is learnable,
proprioception (last action), and localized damage. Nociception is a fixed body
pathway: hazard contact raises the drive error immediately and triggers a minimal
withdrawal reflex that the actor can override after a short delay. Death is real at
the level the system cares about: it ends the life and costs the dynasty budget, not
just the episode. Everything downstream of the body (fear, caution, pain avoidance
strategy) is learned, never specified.

**Alternatives.** Global scalar damage only (a bank balance, not a body). No reflex
(pure learning). Cheap death (episode reset with no dynasty cost).

**Why.** Dawit: touching something hot, feeling pain, and withdrawing is the basic
form of emotion, so the agent needs a self-internalized feedback loop through a body.
Localized sensing turns the body model into a spatial map, which is what makes
"map the world onto my embodiment" (ADR-E11/E12) possible. The reflex is a body
prior, like a spinal arc, not an emotion; it stays ablatable so we can ask whether
fear emerges without it. Death must be costly at the dynasty level or "fear of death"
has nothing to be about.

---

## ADR-E15 — Pain is grounded in loss of capacity, not in a penalty term

**Decision.** A signal is internalizable only if it reports a change in the agent's own
capacity to act, learn, or persist, and the agent has to learn the link between the
sensory precursor and that change. So injury is not a reward penalty. Injury degrades
the body that computes: movement on the injured side fails with probability
proportional to damage; sensor noise on that side rises; energy drains faster while
injured (healing costs); damage heals slowly only when the agent rests. The drive `D`
is defined over energy (and optionally perceived impairment), never over an abstract
"damage is bad" term. Skin contact and warmth are uninterpreted observations; their
meaning is learned by the body model from their consequences. Config flag
`pain_grounding: capacity | penalty | both` so the two can be compared.

**Alternatives.** Large negative reward on hazard contact (mainstream). Cheap, but it
is a label: the agent learns "red squares are bad," not "things that impair me are
bad," and large penalties produce the known timid-agent failure.

**Why.** Dawit's doubt: what can a pain signal be such that the being internalizes it?
Answer: pain is grounded when injury changes the agent's own functioning, so the agent
discovers on its own that it dislikes injury because everything it wants gets harder.
Testable prediction: capacity-grounded agents avoid a **novel** hazard type after one
or two contacts (they learned the consequence); penalty-grounded agents avoid only the
trained surface. This is the internalization test and it is cheap.

---

## ADR-E16 — The world is custom-built, Gymnasium-compatible, and verified against a reference

**Decision.** No existing environment has a body with localized capacity-degrading
injury, hidden regimes, and dynasty-level death cost, so the world is ours. It will
(1) expose the Gymnasium API (single-env wrapper over the batched torch core) so
standard tooling and reviewers recognize it; (2) ship with a pure-Python single-env
reference implementation, and the batched torch version is verified bit-exact against
it over tens of thousands of transitions, exactly as `igen_ppo/scripts/verify_*_gpu.py`
did for MinAtar; (3) carry property tests (energy accounting, death conditions, regime
dwell distribution, reflex timing, injury effects on movement/sensing); (4) be
calibrated with a random policy and a hand-scripted forager so we know it is neither
trivial nor impossible before any learning run. MinAtar (published, verified port)
remains the regression benchmark; Crafter is the optional external check.

**Alternatives.** Adopt Crafter or MiniHack as the primary world. Rejected for now:
no skin, no capacity-grounded injury, no parent channel; Crafter's 64x64 pixels also
push the parameter budget.

**Why.** Dawit asked whether the world is verified like a Gym env. It is not built yet;
this record commits to the same verification discipline the previous line used, so the
world is trusted before results are.

---

## ADR-E17 — Staged worlds behind one fixed body interface

**Decision.** The agent's body interface is fixed across the project: a skin vector
(per-part contact type and intensity), a capacity vector (per-part actuation success
and sensor noise), energy, and proprioception. Worlds are swapped behind it, in stages:
- **Stage A (now): custom torch grid world** (ADR-E07/E14/E15/E16). Cheap, deterministic,
  bit-exact verifiable, exact isomorphic/MU variants. Where z, pain grounding, the
  parent channel, and the emergence criteria get established.
- **Stage B: 2D physics with a jointed body.** Candidates: a custom batched Box2D-style
  core, or Kinetix (JAX, procedurally generated rigid-body agents and levels, contact
  info per part). Skin = contact per part; injury = motor gain reduction + sensor noise.
  "Bump and collide" becomes literal; isomorphic variants become same-mechanism,
  different-geometry.
- **Stage C: MuJoCo for manipulation.** Native touch sensors on fingertips are skin;
  actuator gain is capacity; fragile objects break above a force threshold; fatigue
  reduces gain with use. Gymnasium-Robotics / robosuite / Meta-World supply recognized
  tasks; we add the body signals.
External checks: Crafter at A/B; Meta-World or Adroit at C.

**Alternatives.** Go straight to physics. Rejected: control difficulty confounds the
emergence question; a null result would be uninterpretable. Adopt Crafter as primary.
Rejected: no skin, no capacity-grounded injury, pixels strain the parameter budget.

**Why.** The mechanism is isolated where the world is simplest and verified where it is
richest. Fixing the body interface means the four modules never change when the world
does, which is itself a test of the architecture.

---

## ADR-E18 — Occluded senses: predictive substitution, not a hand-written Kalman filter; plasticity deferred

**Decision.** (1) Sensor occlusion becomes an ablatable pressure and a probe: at
training time (flag `sensor_dropout`, default off in the first sweep) individual body
sensors (a skin side, a warmth side, energy) are masked at random per step; at evaluation
(probe B11) chosen sensors are removed outright. (2) A masked sensor is replaced by the
body model's own prediction of it, with a one-bit "missing" flag appended per sensor, so
the mode module and actor keep deciding on the agent's best estimate of its body. This is
a predict-correct loop across two modules (body model predicts, GRU corrects), i.e. a
learned nonlinear Kalman-like filter; **no hand-written Kalman filter is added.** (3)
Module-level dropout is **not** used in Step 1. (4) z-modulated plasticity (the child's
own z gating per-module learning rates or fast weights, the internalized form of the
parent's lr knob) is deferred to Step 3.

**Alternatives.** A literal Kalman filter on interoceptive state: rejected, it assumes
known linear dynamics the agent is supposed to learn (ADR-E15) and it is designed content
(ADR-E02). Module dropout for graceful degradation: rejected for Step 1 because modules
trained to compensate for each other blur the lesion battery (ADR-E13) that tells us what
each module does. Structural rewiring (grow/prune): too much machinery for the question.

**Why.** Dawit asked for something like neuroplasticity: deciding under occluded or
missing senses, and rewiring. Predictive substitution is the cheapest mechanism that
matches the definition of understanding (IDEA §1c: internal state predicts self-relevant
consequences before they happen), gives the body model a capability to die in a lesion
(without it, occlusion kills the agent), and adds a pressure that only pays off if the
body model is good. Plasticity proper belongs with internalization, where emotion
modulating learning is the point.

---

## ADR-E19 — Interoception reaches action only through the affect channel

**Decision.** The actor no longer receives the **interoceptive** part of the body vector (energy and
per-side damage). It still receives skin contact, warmth and the last action, which are touch, heat
and proprioception: senses about the world, routed to sensory cortex directly in biology. The body
vector in full still feeds the mode module and the body model, and the **critic** (a training
device, never deployed) keeps full access — an asymmetric actor–critic; a blind critic only adds
policy-gradient noise. `actor.sees_body: false` (default); the previous wiring remains an ablation
arm. Amended 2026-09-21 after a learning probe: removing skin/warmth too slowed learning 2–3× for no
principled reason.

**Alternatives.** Keep the direct body input and hope the parent channel makes z informative
(sweep 1: it did not; C2 ≈ 0.006 nats, the actor barely read z).

**Why.** Sweep 1 showed the actor had no reason to read z when it could read the body directly.
This is a *route* decision, not a semantic one: nobody tells z which dimension is hunger. It is
also the biologically faithful slot (interoceptive signals reach decision-making through the
affective pathway; Craig, Damasio, Barrett). Consequence for the criteria: valence w.r.t. the
*current* body becomes structural, so C2 and C3 are sharpened to what z carries **beyond the current
observation** (C2: probe with planes+body vs planes+body+z; C3: partial correlation given the body,
already in place), and the decisive tests become anticipation (C3), appraisal at latent events (C4)
and the graded negative-control contrast (FDR S2 revised).

---

## ADR-E20 — Latent regimes: the world's hidden state must be learnable only from consequences

**Decision.** Two additional regime chains that are invisible on screen: *nutrition* (food restores
×1.0 or ×0.4 energy, identical appearance) and *fragility* (contact injures ×1.0 or ×1.75). Same
switch probability and dwell as the visible chains. `info` carries `k_nut`, `k_frag` and a
`latent_switch` flag for the experimenter; C4 now triggers on latent switches.

**Alternatives.** Keep only the visible chains (food density, hazard count and motion).

**Why.** Sweep 1's "hidden" regimes were readable from the planes (hazard count, food density),
so tracking them required no memory and no appraisal. A regime the agent can only infer from
what happened to its own body when it ate or was hit is exactly what a slow, valenced, surprise-
driven state is for (mood as momentum; body-model error as the trigger). Verified bit-exact on
both worlds after the change.

---

## ADR-E21 — A filter bank of timescales on z; longer credit windows; a parent that decides more often

**Decision.** z keeps 4 dimensions but each has its own EMA rate: (0.3, 0.1, 0.03, 0.01), i.e.
memories of ≈3, 10, 33 and 100 steps. The recurrent replay chunk goes 32→64 with burn-in 16.
The parent decides every 5 updates instead of 10 (30 decisions per generation, 120 per run).

**Alternatives.** One rate for all dims (sweep 1: a=0.1, ≈10-step memory, no room for anything
slow); full-rollout BPTT (4× replay cost).

**Why.** Sweep 1: ρ_u(20)=0.17, the parent's log-std never moved. The filter bank is a slot for
slowness (the writer chooses which dim carries what); the slowest rate violates math/04 Prop 2's
10q bound deliberately (it tracks a regime within ~1/5 of a dwell) and this is documented. The
parent still gets few decisions; this halves the deficit rather than fixing it. Sweep 2 tests all
three of E19–E21 together against the same arms; if it passes, the E19/E20/E21 ablations follow.

---

## ADR-E22 — Decisions that depend on belief, not only on the current reading

**Status.** Decided and implemented 2026-09-22 after sweep 2 batch 1; world v3 verified bit-exact
and calibrated (`math/01` addendum); gates and smoke pass; **not yet run at scale** (box terminated).

**Decision.** Change the world so that the best action depends on internal state
*and* on the agent's belief about the latent regime:
1. **Movement costs energy**: drain ×2 while moving, ×1 at rest. Resting becomes a real option;
   whether to search depends on hunger and on how the world has been treating the agent lately
   (poor nutrition → searching is a worse bet).
2. **Guarded food**: food adjacent to a hazard restores ×2. Approaching it is worth it when hungry
   and when contacts have been mild; not when full or when the fragility regime is high.
3. **Crippling injury, faster healing**: move-failure at full damage 0.6 → 0.9, healing at rest
   0.02 → 0.05. Resting when hurt and fed becomes optimal; foraging while crippled is futile.
4. **C5 redesign**: causal tests target the state-dependent behaviors: food approach vs energy
   tercile, guarded-food approach vs energy and vs recent contact history, rest vs damage. Clamping
   the energy direction of z must move food approach in the predicted direction; shuffling z must
   remove the hunger dependence. B2 becomes behavioral: after a latent switch, does foraging range
   / guarded-food approach change within ~100 steps.

**Why.** Sweep 2 showed the route works (hunger reaches action only through z and the agent eats
94% vs 56% when hungry vs full) but nothing beyond the current body emerged: no anticipation, no
reaction to invisible switches. Nothing in the world required it. Emotions are compressed
*valuation under uncertainty about the world*; the world must contain choices where that
valuation changes the answer. This keeps the slot-and-pressure principle (ADR-E02): it changes what
the world demands, not what z means.

**Calibration (done).** Scripted forager: plentiful life 830–930 (μ_move ≈ +1.3δ), scarce life ≈ 100
(μ_move ≈ −0.6δ: foraging blindly starves; resting loses less); random policy life ≈ 60. Values:
move_cost_mult 2.0, guarded_food_mult 2.0, move_fail_at_full 0.9, heal_per_rest_step 0.05.

---

## ADR-E23 — Body-grounded perception and action: isomorphism with the self as source domain

**Status.** Decided and implemented 2026-09-22; gates/smoke/transfer probe below; not yet run at scale.

**Decision.** The agent knows objects and actions by what they do to its body, not by their color or
id. Two associative memories with a fixed update rule and **no learned parameters**:
- `G_obj[p]` for each observation plane: [Δenergy, Δdamage, skin intensity, blocked] observed on
  contact, updated by an EMA (rate 0.3) from the agent's own contact events. Perception never sees
  the raw type planes; it sees the grid re-encoded as agent-plane + these four consequence channels.
  A never-seen object looks like nothing until it does something. The food row's Δenergy tracks the
  invisible nutrition regime; the hazard row's Δdamage tracks fragility: the agent's *belief about
  the hidden world* is a readable quantity (criterion B5).
- `G_act[a]` for each action id: the displacement it produced (identity prior, EMA from observed
  moves). The actor chooses an *intent* (stay/up/down/left/right); the executed id is the one whose
  grounded displacement matches. Relabeled actions re-ground within a few moves.
- The update magnitudes (surprise about what things do) are two extra inputs to the mode module:
  appraisal as a consequence of the mechanism, not a formula.
Tables persist across generations via the snapshot (world knowledge is inherited like weights) and
keep updating during evaluation, so transfer to a recolored / relabeled world is re-grounding, not
re-learning. `grounding.enabled: false` is the ablation arm `no_grounding`.

**Alternatives.** Data augmentation (random recoloring during training): gives invariance without
understanding, and cannot handle a genuinely new object. A learned object encoder with contrastive
losses: adds a loss and parameters for something a fixed associative rule already does.

**Why.** Dawit: "make isomorphisms into its own internal self." Sweep 2's agent transferred 99% to a
mirrored world but 66% to recolored planes and 48% to relabeled actions: its knowledge lived in
the color and id wiring. Hofstadter's isomorphism, with the body as the source domain, means the
internal representation IS the consequence to the self, and surfaces are mapped onto it by
experience. This is the slot-and-pressure principle applied to perception: we fix what the memory
stores (body signals) and how it updates; we do not say what food is.

---

## ADR-E24 — Proposed: uncertainty about consequences, because pessimistic body-beliefs are self-confirming

**Status.** Proposed 2026-09-22 from sweep-3 evidence. **Accepted and implemented 2026-09-27 as ADR-E38
part A** (math/05); the definition there replaces the sketch below (staleness + surprise, noisy-OR).

**The finding that motivates it.** Body-grounded actions transferred (relabeled actions recovered to
0.95 of baseline survival vs 0.41 without grounding) but body-grounded *objects* did not (recolored
planes 0.54 → 0.61, no better than the ungrounded control). The mechanism is not a coding bug. When
the planes are permuted, `G_obj`'s rows are attached to the wrong types, so **food now looks
harmful**. The agent therefore avoids it — and an object you avoid is an object you never touch, so
the row that would correct the belief is never updated. A wrong pessimistic belief about a
consequence is self-confirming. (Actions escape this because every single move updates `G_act`
whether or not the agent wanted the outcome; feedback is unconditional. Object feedback is
conditional on approach.)

**Decision (proposed).** Give the agent the *information* that a belief is uncertain, and let it
learn what to do with that, rather than hand-coding "approach unknown things":
1. `G_obj` gains a 5th channel per row: a normalized **uncertainty** — an EMA of the magnitude of
   recent updates to that row, divided by its own running scale, plus a term that decays with the
   number of contacts. A never-touched row reads maximum uncertainty; a stably-grounded row reads ~0.
2. That channel is part of the encoding the perception module sees, so an uncertain object is
   *visibly* uncertain in the input, not silently wrong.
3. Its batch mean also joins the mode module's inputs (alongside the two existing surprise scalars),
   so a world in which many beliefs have just become unreliable is a distinguishable internal state.
4. Nothing rewards approaching uncertain objects. The pressure is intrinsic to the task: an agent
   that re-grounds eats sooner. If curiosity is worth having, it has to be learned.

**Predictions (pre-registered).** (a) Recolor transfer improves on the second visit (target > 0.85,
matching the action case) and the ungrounded control does not move. (b) In the *first* rollout of a
recolored world, approach to high-uncertainty objects is above the trained-world baseline — i.e. the
agent investigates. (c) The uncertainty input becomes a component of z that spikes at recoloring and
at latent regime switches, which is the first thing that would make C4 non-null.

**Alternatives.** Index `G_obj` by appearance rather than plane id (does not help: the appearance is
exactly what changed). Seed a new row from the nearest grounded row (an analogy prior; cheap, worth
adding alongside, but it guesses rather than checks). Hand-code an approach bonus for unknown objects
(rejected: that is designing curiosity in, violating ADR-E02).

**Why this matters beyond the bug.** It is the first place where the architecture *needs* something
emotion-like for a concrete reason: without a drive to investigate, body-grounded knowledge cannot
recover from being wrong. Curiosity stops being a nice idea and becomes a requirement of the
mechanism.

---

## ADR-E25 — Before improving the parent, test whether the parent's action space has any headroom

**Status.** Diagnostic launched 2026-09-22 (sweep 4); conclusion pending.

**The finding that motivates it.** Sweep 3: learned parent −0.289 ± 0.016, random parent
−0.286 ± 0.022, telemetry parent −0.284 ± 0.013 — a three-way tie; only fixed-default vanilla
(−0.416) differs. The reason is mechanical, not mysterious: `ParentLearned` initialises its mean at
(ent 0.06, lr 1.0, γ 0.97) with `log_std` clamped ≥ log(0.15) and observed to stay near log(0.6), and
`ParentRandom` samples ent ~ U[0.02, 0.10], lr ~ U[0.5, 1.5]. **The two are nearly the same policy.**
For the learned parent to win it must (a) have something to learn — a knob setting or schedule that
is actually better — and (b) be able to learn it. (a) has never been tested.

**Decision.** Test (a) first, with fixed and scheduled curricula, before touching the parent:
`fixed_ent002 / 004 / 006 / 010` (constant knobs, 3 seeds each) and `anneal_ent` (entropy 0.10 → 0.02
over the dynasty). If all of 0.04–0.10 tie, the action space is flat above a threshold and **no parent
of any design can win it** — the honest fix is then to give the parent a lever with real consequences,
not a better learning rule. If they differ, or if annealing beats every constant, there is headroom
and the parent's learning is the problem.

**Also launched: `learned_v2`,** which fixes the two learning defects that are clear regardless:
window returns-to-go discount 0.8 → **0.97** (the old value gave an effective credit horizon of ~5
windows ≈ 25 updates, far shorter than the horizon over which a curriculum pays off), learning
generations now include generation 0 (`learn_from_gen0`, +50% decisions), and the parent decides every
3 updates instead of 5 (+67%). Together ~150 decisions per run instead of 60.

**Candidate levers with real headroom, if the diagnostic says the current ones are flat.** The
grounding rates `eta_obj` / `eta_act` (how fast the child revises its beliefs about the world) are the
most interesting: fast is right after a regime switch, slow is right in a stable world, so the optimal
value is *state-dependent by construction* — which is exactly what a fixed or random curriculum
cannot do and mood-as-momentum is for (Eldar). Others: the z noise σ, the body-model loss weight, and
widening the entropy range past 0.10.

---

## ADR-E26 — The parent is updated per window, not per generation; and gradient descent is not assumed to be the right optimizer

**Status.** Implemented 2026-09-22 (`learned_v3` arm, sweep 5); the optimizer question is open.

**The defect.** `reinforce_parent_generation` was called once per generation. With 4 generations and
learning generations 1–2, the parent received **two Adam steps per run**. Verified from sweep-3
records: `log_std` −0.514 → −0.517 (init −0.511), knobs (0.0600, 1.000, 0.9700) → (0.0589, 0.975,
0.9705). The learned parent was therefore a *constant curriculum frozen at its initialization*, which
is exactly why it tied `ParentRandom` (whose mean is the same point) in sweep 3, sweep 1, and the
original `igen_ppo` line. No previous explanation was needed.

**Decision.** The parent becomes an actor–critic over windows: at each window boundary, advantage
`A_i = R_i + γ_p V(x_{i+1}) − V(x_i)` (normalized by a running Welford scale, since single-sample
advantages are unscaled), one policy-gradient step, one value-regression step. ~150 updates per run
instead of 2. Entropy coefficient 1e-2 → 1e-3 and the `log_std` floor 0.15 → 0.05, so the parent can
*narrow* its sampling once it has learned something; the old floor kept it near-uniform, i.e. kept it
behaviourally identical to the random parent. `parent.update_mode: per_generation | per_window`; the
old path is retained as the baseline.

**On whether gradient descent is the right fix (Dawit's question).** Fixing the two-step bug was
mandatory — the method was never running — but policy gradient is a poor estimator for 3–5 continuous
knobs from ~150 very noisy samples. Methods needing only *ordinal* comparisons (population-based
training, CMA-ES, cross-entropy method) are the standard choice in that regime, and we already run 5
seeds per arm in parallel, i.e. a population, for free. **However:** the child's bottleneck `z` is
trained by the gradient of the parent's log-probability (`math/03`), and that is the only pressure
making `z` informative to anything but the child itself. So the parent must stay a *differentiable*
policy even if its own weights are eventually updated by a population method. Those two uses are
separable, and the intended end state is: differentiable parent policy (for the sender gradient) +
population-based updates of its weights (for sample efficiency). Not implemented; recorded so the
choice is deliberate rather than inherited.

**What must be true for any of this to matter.** The headroom diagnostic (sweep 5) must show that
some curriculum in the knob ranges actually beats another. If every setting from 0.04 upward ties,
no optimizer can win and the fix is a lever whose right value is state-dependent — the grounding
rates `eta_obj` / `eta_act` being the candidate (ADR-E25).

---

## ADR-E27 — Search curriculum SCHEDULES by population selection, not by policy gradient

**Status.** Implemented and running 2026-09-22 (`scripts/search_schedule.py`).

**Evidence.** Sweep 5: a hand-written entropy anneal (0.10 → 0.02 over the dynasty) scored
−0.271 ± 0.010 / life 152, beating every constant (best −0.313), every learned parent, and every
random parent ever run — while `learned_v3`, the parent with the ADR-E26 fix and **150 gradient
updates per run**, reached only −0.301 ± 0.042 with 2.5× the seed variance. Headroom exists, the
representation exists (the parent receives `gen_frac`), and policy gradient still cannot find it.
The reason is the estimator: ~150 samples of a very noisy per-window reward cannot resolve three
continuous knobs.

**Decision.** Search a 6-number linear schedule — start and end value for entropy, lr scale and γ,
interpolated over `gen_frac` — by cross-entropy method with truncation selection: 20 candidates from
a broad prior, rank by deployed level on **one seed each**, keep the top 4, perturb into 20 children
with shrinking σ. Deterministic schedules had seed spreads of ±0.002…0.011 in sweep 5, so a single
seed is enough to *rank* them, which is exactly the ordinal information a population method needs and
the quantity policy gradient could not exploit. Entropy is allowed up to 0.30, well past the old
`_ENT_CEIL = 0.10`, because 0.10 was the ceiling of the winning arm and may itself be the binding
constraint. No probes or traces during the search (speed); the winner is validated on 5 seeds against
`anneal_ent` and `learned_v3`.

**Relation to the thesis.** This optimizes the *parent's* weights by a non-gradient method while the
parent stays a differentiable Gaussian policy, so the child's sender gradient (math/03) — the pressure
that makes `z` informative — is untouched. The schedule found here also becomes the strong baseline
that any learned, state-conditioned parent must beat to justify itself.

**Engineering note worth keeping.** The first launch silently produced no results because `xargs`
performs its own quote processing and stripped the quotes around a JSON argument. Specs are now passed
as file paths (`--arm-json-file`) with no quotes anywhere in the command line, and the search aborts
loudly if any candidate yields no result instead of scoring it −inf and ranking on garbage.

---

## ADR-E28 — The entropy ceiling was the binding constraint on every parent ever built

**Status.** Fixed and under test 2026-09-22 (`parent.ent_ceil`, arm `learned_v4`).

**Finding.** `_ENT_CEIL = 0.10` in `agent/parent.py`, inherited unexamined from the original
`igen_ppo` line, bounds `ranges()` and therefore bounds *every* curriculum any learned parent can
emit. The ADR-E27 search, which is not routed through `ranges()`, found that the best curricula open
at entropy **0.133–0.286** — outside that box. Five of six round-1 finalists and the validated winner
all start above 0.10. **Every learned, heuristic, telemetry and random parent in this project, and in
the original line, was architecturally forbidden from the region that works.** The winning arm of
sweep 5 (`anneal_ent`, 0.10 → 0.02) was starting exactly at the wall, which is why it looked good.

**Decision.** `_ENT_CEIL` becomes per-run configurable (`set_ent_ceil`, config `parent.ent_ceil`),
and `parent.init_knobs` lets a parent start from a known-good curriculum. Arm `learned_v4`:
per-window actor–critic parent (ADR-E26), ceiling 0.30, initialized at the searched winner's opening
values (0.133, 0.70, 0.956).

**Why this is the decisive test of the thesis.** `learned_v4` starts *at* the best blind schedule and
can express anything the search found. If reading the child's affective state is worth anything, it
must now beat a schedule that ignores the child entirely, from the same starting point, with the same
ceiling. If it cannot, the honest conclusion is that the curriculum in this world is open-loop — a
function of time, not of the child — and the parent-child premise needs a task where the right
intervention genuinely depends on the child's state (the grounding rates of ADR-E25 being the
candidate lever).

**Caveat recorded in advance.** `learned_v4` inherits the sampling noise that made `learned_v3` the
highest-variance arm (±0.042 vs ±0.008 for a deterministic schedule). A policy that samples around a
good schedule pays a noise tax the schedule does not. Beating the schedule therefore requires the
state-conditioning to be worth more than that tax.

---

## ADR-E29 — Give the parent the one lever a clock cannot beat: the child's belief-revision rate

**Status.** Implemented and running 2026-09-22 (box 18:56 UTC), arms `eta_*` in `results/eta`.

**Why the previous levers could never vindicate the thesis.** Sweep 5 and the ADR-E28 test showed the
optimal curriculum in this world is **open-loop**: a searched blind schedule (−0.234, and −0.192 after
a third search round) beats the state-conditioned parent (−0.287) with Cohen's d = −6.7 and disjoint
seed ranges, and the parent also ties uniform random. Entropy, learning rate and discount have right
values that depend on *how far through training you are*, not on the child. A parent reading the child
can at best match a clock on those knobs, and in practice pays a sampling-noise tax for trying.

**Decision.** Add a fourth knob: `eta_obj`, the rate at which the child's body-grounded object memory
(ADR-E23) revises its beliefs, range [0.02, 0.60]. Its optimal value is state-dependent **by
construction**: after a latent regime switch the food row of `G_obj` is wrong and fast revision pays;
in a stable regime fast revision only injects noise into an already-correct belief. Crucially, latent
switches occur at **random times** (geometric, q = 0.002), so *no function of `gen_frac` can predict
them*. A blind schedule is provably unable to track this lever; only something reading the child's
situation can. The child's surprise signals (`err_obj`, `err_act` from ADR-E23) are already inputs to
the mode module, so the information needed is present.

**The experiment is a controlled one.** All five arms run the **same** searched curriculum schedule
(ent 0.216 → 0.005, lr 1.49 → 0.65, γ 0.956 → 0.966); only how `eta_obj` is set differs:
`eta_fix010 / eta_fix030 / eta_fix060` (constants, 3 seeds each), `eta_sched` (blind 0.60 → 0.10,
3 seeds), `eta_learned` (the per-window parent sets it from `z̄`, 5 seeds; the three curriculum knobs
stay on the schedule via `learn_eta_only`, so the *only* difference from the blind arms is this one
state-conditioned quantity).

**Pre-registered prediction.** `eta_learned` beats the best blind `eta` arm, and the margin should show
up specifically in recovery after a latent switch (criterion B2's behavioural part) and in B5 belief
accuracy. **If it loses here too, the honest conclusion is that this world does not contain a decision
whose right answer depends on the child's internal state, and the thesis needs a different world —
not a better parent.** That is the last excuse available, and it is stated before the result.

---

## ADR-E30 — Two fixes: score every arm on the true drive, and pre-test a lever before building a controller for it

**Status.** Implemented 2026-09-23 (no compute; box released). World re-verified bit-exact.

### (a) A measurement bug in sweep 3, found while building the next lever
`BatchedWorld._drive` served **both** the training reward and `info["D_after"]`, which becomes the
reported `level`. Under `pain_grounding: penalty|both` that function adds `penalty_weight * Σd²`, so
the `penalty_grounding` arm of sweep 3 was **scored on a different metric than every other arm**.
Its reported −0.295 vs `all_pressures` −0.289 is therefore not a comparison, and OBS 5.6 finding 5
("capacity vs penalty grounding is a tie") is withdrawn.

**Fix.** Two explicit drives: `_drive_true` (energy only) is the metric for every arm, always;
`_drive_train` (true + `w_damage`·Σd²) is what the child is trained on. This restores the original
line's ADR-006 guarantee — a parent cannot inflate its own score by changing the child's objective —
and it is now structural rather than incidental. Mirrored in `reference.py`; bit-exactness re-verified
(12,000 + 12,000 transitions, 0 mismatches).

### (b) The candidate lever: what the child currently cares about
`w_damage` ∈ [0, ~1.5] scales how much the child is *trained* to avoid damage, on top of the capacity
effects it already suffers. Evaluation is unaffected. Why this is the most promising lever yet:
- **It should have range.** Mis-weighting is expensive in both directions: too low and the child gets
  crippled (movement failure 0.9 at full damage), too high and it wastes energy avoiding cheap scratches.
- **Its optimum should move with the hidden state.** In the high-fragility regime (injury ×1.75)
  caution pays; in the safe regime it is waste. Fragility is latent and switches at random times, so
  **no clock can track it** — the failure mode that sank entropy, lr and γ (ADR-E28).
- **It is the thesis, mechanically.** A state-dependent re-weighting of what the agent cares about is
  what an emotion *is* (fear up-weights damage, hunger up-weights energy; ADR-E11's "reward weights
  over the map"). If the parent learns this and the child later reproduces it from `z`, that is
  internalization in the most literal form available.

### (c) The discipline that should have prevented the last wasted run
`scripts/lever_headroom.py` grids any candidate knob over blind constants × worlds pinned to fixed
regimes, and answers two questions before a controller is built:
- **Q1 RANGE:** is the spread across constants ≫ the within-arm seed noise? (`eta_obj` failed: 0.005
  vs 0.008. A 6× change in the knob moved performance less than one seed of noise, so the ADR-E29
  experiment was void before it started.)
- **Q2 MOVEMENT:** does the *argmax* differ between regime conditions? If one constant is best
  everywhere, a constant or a clock beats any parent and the controller can only pay a noise tax.
It prints `VERDICT: build the controller` only when both pass. **No parent arm gets built for a lever
that has not passed this test.** Cost ~15 min of one GPU versus the 45 min plus three files of
plumbing that ADR-E29 cost.

**Next run, when compute returns (~24 runs, ~45 min):**
`lever_headroom.py --knob w_damage --values 0 0.25 0.5 1.0 --conditions safe:1,0,0,0 fragile:1,1,0,1 --seeds 0 1 2`

---

## ADR-E31 — The parent was blind by construction: give it PER-ENVIRONMENT control

**Status.** Diagnosed with measurement 2026-09-23; the fix is specified here, not yet implemented.

**The measurement that explains six sweeps of ties.** Every environment in the batch runs its **own
independent** hidden regime chains (`k_food`, `k_haz`, `k_nut`, `k_frag` are per-env tensors). Measured
on a saved trace: across-env sd of `k_food` at a single instant = **0.499**, i.e. at any moment about
half the children are in the scarce regime and half in the plentiful one. And for `z`:

| quantity | value |
|---|---|
| per-env `z` sd (information that exists) | 0.089–0.108 |
| **batch-mean `z` sd over the whole run (what the parent is handed)** | **0.021–0.048** |
| ratio seen / exists | 0.24–0.46 (and this trace had B=32; at B=256 averaging is 2.8× stronger) |

`parent_input()` returns `z.mean(0)`. **The parent is given the average of 256 children who are in
different worlds.** The mean of "this child is starving" and "this child is thriving" is "nothing is
happening". There is no single curriculum that is right for that mixture, so the optimum collapses to
a function of training time — which is exactly what the searched blind schedule is, and exactly why it
won by d = −6.7 (ADR-E28). **The conclusion of ADR-E28/E29 that "this world contains no
state-dependent decision" is withdrawn: the experiment could not have detected one.**

**Decision.** The curriculum becomes per-environment. The parent maps each env's own `z_b` to that
env's knobs, so a batch of 256 children receives 256 curricula. Which knobs admit this:
- `w_damage` (ADR-E30): per-env reward weight — trivially per-env, it is already a scalar multiplying
  per-env damage.
- `eta_obj` (ADR-E29): the grounding tables are already per-env, so the rate can be too. (Inert on its
  own, but per-env it is a different question.)
- `ent_coef`: the entropy bonus is a per-sample loss term; weight each env's entropy by its own value.
- `gamma`: GAE is computed per-env; γ can be a (B,) tensor.
- `lr_scale`: **cannot** be per-env (one optimizer). Stays global, from the searched schedule.

**Why this is the first setup in which a parent can win on merit.** A blind schedule emits one value
for all envs at time t, so it *provably cannot* express a per-env policy. The information the parent
needs demonstrably exists (across-env sd 0.089 vs batch-mean sd 0.038). And it is the correct analogue
of the thesis: a parent regulates *this* child, not the average of 256 children — which is also the
only version in which "the child internalizes its parent" is even meaningful.

**Headroom pre-test first (ADR-E30c), and it is unusually clean here.** Pin the world to one regime
per condition and grid the knob: if `w_damage`'s argmax differs between `safe` and `fragile`, then a
per-env parent that can tell those apart has something to win that no global value can capture. Only
then build the controller.

---

## ADR-E33/34/35 — The four untested capabilities, implemented

**Status.** All four implemented and exercised locally 2026-09-23; world bit-exact in every variant;
none has been run at scale.

**E33 — MU-variants: worlds where the trained strategy provably cannot work.** Hofstadter's second
capability (notice the rules cannot reach the goal, change level) had never been touched.
`world.mu_variant`:
- `fire_cooks` — food spawns **only** 4-adjacent to an active hazard, so a policy that simply avoids
  hazards starves. Avoidance is no longer a valid strategy; the agent must approach what hurt it.
- `inverted` — food injures and hazards restore energy. Every entry in the body-grounded object memory
  (ADR-E23) is now backwards, so this is also the sharpest possible test of re-grounding.
Both verified bit-exact against the reference world (12,000 transitions each, 0 mismatches) and all
property tests pass in all three variants.

**E34 — Internalization: withdraw the parent.** `parent.withdraw_after_gen: G_w`. From that generation
the parent is silent and the child runs on default knobs, while what the parent *would* have said is
still computed, so a probe can ask whether `z` predicts it. This is the core claim of ADR-E11 — that
emotion is internalized parenting — and it had never been run. Note it only becomes meaningful with
per-environment control (ADR-E31): a child cannot internalize a regulator that was reading the average
of 256 children.

**E35 — Bounded compute (pressure P2).** Lookahead depth is chosen from `z` and **charged in energy**:
the body model rolls its own prediction forward `depth` times, and the world adds
`plan_cost × (depth − 1)` extra drain units for that step. Thinking is now an action with a price, which
is the condition under which an arousal-like state is worth having (FDR §4). Off by default
(`plan_max: 1`); verified at `plan_max: 3` (depth 2 chosen, 0.50 drain units charged).

**B11 — Occlusion.** A removed sense is replaced by the body model's own prediction with a missing-flag
set, not by a zero (a zero is a lie the agent cannot detect). Verified: removing each sense in turn
costs 0–12% of survival, skin being the most load-bearing.

**A fifth silent-config bug, found by the signature and not by luck.** All three `mu_variant` arms first
returned *identical* numbers. Cause: `WorldConfig.from_yaml` applied the yaml defaults for `n_novel` and
`mu_variant` **after** the override loop, so those two overrides were discarded — which also means the
`n_novel` override used by probe B4 had been silently dropped in every earlier sweep. Fixed, and
`from_yaml` now raises on an override key that does not exist rather than ignoring a typo.

---

## ADR-E36 — Autotune throughput on the actual GPU; the wall-clock estimate was an unoptimised one

**Status.** Implemented 2026-09-23 (`scripts/autotune.py`, stage 0 of `scripts/run_queue.sh`).

**The arithmetic that shows we were leaving most of the card idle.** One update does roughly 280 GFLOPs
of real work (the replay re-runs the perception CNN over T×B_mb samples, 4 minibatches × 4 epochs).
An A100 does ~19 TFLOP/s fp32, so that is **~15 ms of compute** — yet a measured update took **3.92 s**.
Under 1% utilisation. The work is not the bottleneck; the number of separate kernel launches is.
A local profile confirms the shape of it: the replay is **92%** of an update (9.50 s of 10.3 s on the
Mac), and it issues ~1000 sequential GRU-cell calls each on only 128 samples.

**Why I could not tune this locally.** On a CPU the same replay is *compute*-bound, so chunk size makes
no difference at all (9.0 s at chunk 16 vs 9.3 s at chunk 64). The knob that matters on a GPU is
invisible on a laptop. Guessing would have repeated today's pattern of wrong cost hypotheses
(three so far: rebirth loop, host syncs, vCPU count).

**Decision.** Stage 0 measures `num_envs × chunk × torch.compile` on the real card and writes the
winner to `tuned.yaml`, which every later stage then uses. **The sample budget is held fixed**: raising
`num_envs` by k cuts `updates_per_gen` by k, so transitions per generation
(`updates × num_envs × rollout_len`) is unchanged, and so is the per-env parent's sample count
(`updates / update_every × num_envs`) — only wall-clock changes. The script prints MATCHED/CHANGED so a
budget drift cannot pass silently. Memory per run is budgeted against the card so a 40 GB card skips
configurations that would not fit at the chosen parallelism.

**Validated at tiny scale on CPU:** it correctly found a 4× larger batch with a quarter of the updates
to be **2.33× faster at the same budget**. On a launch-bound GPU the gain should be larger, because
that is exactly the regime where extra environments ride along inside the same sequential steps.

**Honest note on the estimate I gave.** The "3–4 hours" figure was measured on the untuned
configuration. It is a property of how the code batches work, not of the problem, and stage 0 now
attacks it before any long run starts.

---

## ADR-E37 — The parent–child dynasty is a CONSTRAINT, not a hypothesis to be optimised away

**Status.** Standing constraint, set by Dawit 2026-09-23. Overrides expedience.

**Decision.** The parent, the child, and the generational dynasty stay. No experiment may *resolve* a
difficulty by deleting the child, freezing or removing the parent, or replacing the dynasty with a
single long training run. Those moves would make numbers improve while destroying the thing being
built, so they are not available as solutions.

**Why this needs writing down.** Today's best-controlled result is that *silencing* the per-env parent
improves the child (+0.0873 over matched generations), and the strongest curriculum in the project is a
blind searched schedule that ignores the child entirely. A results-chasing reading of that says "drop
the parent." **That reading is forbidden here.** Those findings are diagnostics about Step 1's levers —
curriculum hyperparameters, whose optimum does not depend on the child — not evidence against the
architecture.

**How the distinction is applied.**
- *Allowed and required:* a silenced-parent or blind-schedule arm as a **control**, so any claimed
  parent benefit is measured against the honest alternative. `withdraw` and the searched schedule keep
  that job.
- *Not allowed:* adopting such a control as the **system**, or reporting the project's headline number
  from a configuration with no parent or no dynasty.
- If a lever shows the parent cannot help, the response is to change the **lever** (something whose
  right value genuinely depends on the child's state), not to remove the parent.

**Consequence for the search line.** The searched blind schedule (−0.192) stays a *baseline to beat*,
never the deliverable. ADR-E27's population search is a way to set a strong reference, not a substitute
architecture.

---

## ADR-E38 — The parent shapes the child's WORLD; the child knows what it has not checked (2026-09-27)

**Status.** Accepted, implemented, locally gated. A100 sweep pending. Math: `Step 1/math/05_uncertainty.md`,
`Step 1/math/06_world_shaping.md`.

**Context.** Seven sweeps show every curriculum knob tried (entropy, lr, γ, η, w_damage) has an optimum
that tracks the clock, so a blind searched schedule ties or beats any state-reading parent (OBS 5.10–5.21).
ADR-E37 forbids answering this by removing the parent. The same sweeps show the child's weakest point is
**knowledge that cannot correct itself**: the `inverted` world collapses survival to 0.45 because an
avoided object is never touched, so its wrong body-belief is never revised (ADR-E24).

**Decision.**
*A. The child: belief uncertainty (math/05).* Each object row carries U = noisy-OR(staleness
1−(1−q)^age, surprise m/(m+κ)). An input only (one perception channel, one mode scalar); no loss or reward
uses it (ADR-E02). Proven: range, untouched = 1, monotone, consolidates to ≈0, an avoided row reaches
1/2 after ~346 steps.
*B. The parent: world shaping (math/06).* Per child, the parent sets (food-gift rate, hazard-gift rate,
protection), ordinary objects placed next to that child, injury scaled by (1−π). The curriculum knobs
follow the searched schedule in every arm, so the only thing that differs is the shaping source.
*C. A world where the child's state matters.* A hidden per-env meaning regime (the inverted rule set)
flips independently per child at random times (q = 1/1500). Prop. 1: at every clock time the same
fraction of children needs help, so a blind schedule's best choice is a constant. Prop. 2: the headroom
is oracle − best constant ≥ (1−ρ)·C(k*).
*D. A reward the parent cannot game.* Each window = lesson (3 updates, shaped) → gifts removed → test
(3 updates, unshaped). The parent is scored only on the last 2 test updates. The first test update is a
washout: gate V4 measured that it still carries the lesson's body state (+0.025 / +0.039 on two trained
children), while the scored updates carry −0.0007 (noise).

**Gates before GPU (all passed locally, OBS 5.22).** World bit-exact with flips and shaping on (48 000
transitions, 965 flips, 3 132 gifts, 0 mismatches); zero shaping ≡ the old world state-for-state;
uncertainty P1–P5; agent V1–V3 with the channel on; carry-over V4 after washout.

**The decisive test (pre-registered, math/06 §4).** 9 arms × 5 seeds: none, fixed ×3, oracle ×2, random,
learned, learned without U. G1: oracle − best constant > 3 sd (else the lever has no state-dependent
headroom and we change the lever again, not the architecture). D: learned beats the best constant
(d > 0.8) and random. M: learned's shaping is higher for children whose world flipped recently, which it
can know only through z. U: learned vs learned_noU.

**Why this is the thesis and not a detour.** A parent that notices, from its child's emotional signal
alone, that the child's world has changed, and then arranges safe encounters so the child re-learns what
things mean, is the intergenerational-affect claim in its sharpest testable form. If it works it is the
first result in this project where the parent does something a clock cannot.

---

## ADR-E39 — A parent with several children, credited by learning progress (2026-09-27)

**Status.** Accepted, implemented, smoke-tested; A100 batch pending. Math: `Step 1/math/07_siblings.md`.

**Context (OBS 5.23).** World shaping is the strongest parent lever found (+0.089 deployed in the unshaped
world), but the learned parent never moved from its initialisation. Shaping helps through the child's
network, shared by all 256 environments, while the parent was credited per environment: its signal was
O(1/B) of the effect. Timing help to the hidden flips added nothing (children raised with flips no longer
collapse), so the flip-timed premise of E38 is retired; the lever stays.

**Decision.** The parent raises K = 4 children per generation, each with its own network and world
(64 envs each). It reads each child's affect (mean z) and sets that child's shaping; it is credited by
the child's learning progress between windows (teacher–student curriculum), standardised across siblings
(paired design). The best sibling seeds the next generation. Uncertainty v2 (math/05 §6) in the child;
deliberation depth is a learned per-child action (ADR-E35 revised).

**The fair comparison.** A parent that learns online, in one dynasty, what a ~100-run search found is a
result even at parity; the report prints runs-needed next to level.

**Tests (math/07 §5).** D′ learned ≥ best constant − 1 sd and > random (d > 0.8). M′ the learned
shaping moves from init toward the good region. G2 weaning (hi → 0) vs constant hi. Uncertainty
predictions (b), (c) on v2. Deliberation depth trajectory.

**Robustness (from the lost-results failure of 5.23).** Every run uploads its result files to W&B the
moment it finishes; the queue uploads the verdict and all small files at the end
(`scripts/upload_results.py`, tested).

---

## ADR-E40 — The claim is emergence; test it against plain learning with weights frozen (2026-09-27)

**Status.** Accepted; battery implemented (math/08); runs with the E39 batch.

**Context.** Dawit, 2026-09-27: the focus is that intelligence *emerges* — not that it is passed on
(a "grandparent" / cultural-transmission proposal was rejected on these grounds) — and we need emergent
behaviour that basic learning cannot show.

**Decision.** A pre-registered battery (math/08) against `plain_ppo` (recurrent PPO, same world and
budget, no parent / belief tables / uncertainty, actor sees the body), everything measured with weights
frozen: X1 adaptation when the rules invert mid-life, including with the belief tables frozen so that any
recovery is the recurrent state and z rather than the designed update rule; X2 checking after surprise;
X3 calibrated fear from a protected upbringing; X4 whether z predicts the child's own next-window learning
progress beyond its current level (legible emotion — what a parent could read).

**Honesty rule.** If recovery appears only with live tables, it is the designed grounding rule and is
reported as such, not as emergence.

---

## ADR-E41 — Born, raised, grown up, becomes the parent (2026-09-27)

**Status.** Accepted, implemented, smoke-verified; runs as the next A100 batch. Math: `Step 1/math/09_born_raised_grown.md`.

**Context.** Dawit named the two pillars of the idea: (1) a human-like parent–child relationship across
generations in which the parent *induces* the child's emotions and intelligence, and (2) the child bumping
into and experiencing the world with its own body. A check of the code against them: pillar 2 holds;
pillar 1 held within a generation but NOT across generations — every new child was a clone of the best
previous child's weights and beliefs (born knowing everything, never needing to bump into anything), and
the parent was a separate network that had never been a child. That also contradicted the E40 focus
(intelligence emerges; it is not passed on).

**Decision.** Children are born fresh every generation (fresh networks, empty belief tables; only the
body is inherited). Each lives one generation; schedules and the parent's sense of time run over the
child's age. The best-raised child grows up and parents the next generation, appraising each child's
surroundings with its own life's belief tables; the parenting policy carries over and keeps learning by
doing. The plain-PPO baseline is likewise born fresh each generation with the same per-life schedule.

**Tests.** P1 later generations' children beat generation 0's although nothing is copied into them;
P2 the gain is larger when the parent uses its own life knowledge; P3 no parenting → no gain;
P4 (from saved checkpoints) the child's emotional code aligns with its own parent's. Plus the E39 tests
and the math/08 emergence battery against plain PPO, on these arms. The cloned `fam_*` arms stay in the
code as the E39 reference but are not the system.

---

## ADR-E42 — Emotion from co-regulation: the parent tends the child's body, the child learns to call (2026-09-27)

**Status.** Accepted; implemented; local runs in progress. Math: `Step 1/math/10_coregulation.md` (with references).

**Context.** E38–E41: no emotion-like signal became legible (X4 ΔR² ≈ 0), the learned parent equalled
random, and plain PPO won the (confounded) comparison. Read against the neuroscience of emotional
development — the infant's allostasis is regulated by a caregiver who reads its cues, and the emotional
system is wired around that regulation (Atzil, Gao, Fradkin & Barrett 2018; Feldman's biobehavioral
synchrony); infant crying is a graded, largely honest signal of need that elicits care (Godfray 1991/95) —
our parent lacked exactly that loop: it changed world parameters once per window from the average affect of
64 environments, so a child's momentary state never changed what happened to that child.

**Decision.** (1) The child gets a CALL action (silent/cry, costing energy); the actor sees the body only
through z, so a need-dependent cry can only arise through z. (2) A caregiver hears the call (never the body)
and decides per environment, per step, whether to TEND (feed + soothe). (3) The caregiver's reward is the
child's immediate homeostatic relief (Keramati & Gutkin 2014) minus a cost of care that rises with the
child's age — weaning as a pressure, not a schedule; with the adult cost above the largest possible relief,
tending an adult never pays. (4) The child's own reward includes the relief it receives. (5) One child per
family with all 256 environments (fixes the 1/4-experience confound of OBS 5.27); born fresh; the caregiver
persists across generations. Costly-signalling analysis (math/10 §3): an honest separating equilibrium exists
because the drive is convex; convergence is empirical.

**Tests (pre-registered).** E1 honest distress (cry by need, tend by cry) vs blind and no-listener controls;
E2 need decodable from z; E3 valence correlates that nothing trains (Joffily & Coricelli 2013; Hesp et al.
2021); E4 the child deployed ALONE is no worse than without care (no dependence) and vs plain PPO; X1′
adaptation to food turning poisonous (the inversion probe measured a windfall, OBS 5.27).

**Novelty check.** Closest prior work, Tsubamoto & Horii 2026 (arXiv:2605.07524): parent–infant homeostatic
co-regulation via a naming game — no RL, no damage or death, no generations, no emergent affect.

---

## ADR-E43 — Social referencing: the child understands the world through its parent's emotion (2026-09-28)

**Status.** Accepted, implemented, locally verified; A100/RTX batch pending. Math: `Step 1/math/11_social_referencing.md`.

**Context (OBS 5.30).** Emotion emerged from being raised (honest infant distress, weaning), and the affect
channel is what the agent uses to adapt to a changed world — but that adaptation came from the child's design,
not from the caregiver. The thesis needs emotion to help the child *understand the world*, and pillar 1 needs
the parent to help induce that. Developmental psychology's mechanism is social referencing: one-year-olds
look to a caregiver's emotional expression to decide what an ambiguous thing means (Sorce et al. 1985).

**Decision.** The parent of generation g+1 is the grown child of generation g; it watches each child's scene
with its own networks and belief tables (as if standing there, unhurt) and its own affect z^P is shown to the
child. The child receives z^P in its mode module (its emotional system), so the parent's emotion can reach
action only through the child's own affect. Generation 0 has no grown parent (zero input). Nothing is designed
to be fear; nothing about the world is copied into the child.

**Tests.** S1 generational gain vs generation 0 (pillar 1, testable at last) vs a shuffled-parent control; S2
recovery from poisoned food with the parent watching vs alone vs shuffled; S3 the benefit vanishes when the
child's own z is lesioned; S4 no dependence when alone. Queue `run_queue_e43.sh` (ref_parent, ref_shuffled,
care_learned, plain_ppo × 5; 16 parallel on a 96 GB card, ≈ 1 h 45).

**Next after this (planned, not built):** emotion-guided reasoning (deliberation depth driven by the
confidence signature found in OBS 5.30); the manipulation bridge (Step 4: the same body interface on a
robot hand, with contact/force/damage as skin and pain and a caregiver during early learning).

**ADR-E43 revision (2026-09-28, after three local pilots, OBS 5.32–5.34).** (1) The parent's expression is not
its affect z (by design z carries the body's own state and was shown to carry nothing about the scene) nor its
gut (does not carry what its tables know) but its **as-if bodily consequence per direction**: for each cell next
to the child, what the parent's own belief tables say touching it does to a body. (2) The test world has stable
meanings plus a novel hazard type (the visual-cliff setup); the flipping world hides meaning from any onlooker.
(3) Generations are compared on the same held-out world (paired). (4) Control `cliff_care_reset` separates
caregiving continuity from referencing.

---

## ADR-E44 — Fix the foundation first: one frozen core configuration (2026-09-28)

**Status.** Accepted (Dawit: "yeah fix the foundation first"). Pre-registration: `Step 1/math/12_foundation.md`.

**Context.** Seven batches stacked mechanisms before the base was solid; in the stable world plain PPO beat our
child by a wide margin (OBS 5.35), traced to a crude affect channel (OBS 5.36). **Decision.** Freeze one core
configuration — body, body-grounded beliefs (uncertainty input OFF, OBS 5.37), interoception only through a high-fidelity affect
channel (8 dims, two unfiltered, noise 0.05), the co-regulating caregiver, fresh children per generation — and
switch everything else off (curriculum parent, world shaping, siblings, social referencing, deliberation: documented
negatives). Re-establish the positive claims on this core in both worlds against plain PPO at equal experience.
**F1 (parity with plain PPO in both worlds) gates every other claim.** No new mechanism is added until F1 passes.
Queue: `run_queue_core.sh` (43 runs). Launch only after local evidence that F1 is passable.

**ADR-E44 amendments (2026-09-30, six-lens pre-box review, OBS 5.38/5.39).** Per-life-stage caregiver (the shared-net
caregiver stopped answering infants after generation 0); plain PPO lives one life (no best-of-4 selection);
sham-controlled probe with common random numbers; F1 as a per-world non-inferiority test and a batch gate with a stop
rule; M0 manipulation check; F2/F3/F6 per generation; F4/F5 sham-corrected; queue with a real smoke gate, FAIL
detection and a pull script. **Scope:** the core's caregiver is a separate learner with an innate prior, not the grown
child — pillar 1's "the grown child becomes the parent" is deferred until F1 passes. Launch only after M2 (caregiver at
real life length) and M3 (F1 at 256 envs on the Mac) pass.

---

## ADR-E45 — A developed gut feeling; diagnose the scaling gap before the foundation batch (2026-09-30)

**Status.** Accepted (Dawit: improve the idea; "get that gut feeling really developed"); implemented and gated locally;
diagnostic batch ready. Math: `Step 1/math/13_gut_feeling.md`.

**Context.** OBS 5.40: at 256 envs plain PPO beats our child by 0.12; our child starts worse even at 10 % of training and
plateaus. OBS 5.32–5.33: the gut (body model) predicts nearby danger with R² ≈ 0 although the belief tables know it.

**Decision.** (1) Fast gut: per intent, the one-contact memory's (ΔE, ΔD) for the target cell, into the mode module (the
emotion system); the actor still reaches body and gut only through z. (2) A diagnostic batch of 8 arms × 4 seeds, one
life at 256 envs, that both locates the scaling gap (plain / + grounding / z-route / our child ± crying head) and tests
the developed gut (G1 floor, G2 learning speed, G3 burned once — a never-seen hazard, weights frozen — and G4 the same gut
handed straight to a plain actor). The foundation batch (ADR-E44) waits for this result.

**ADR-E45 amendment (2026-09-30, OBS 5.41), before any box data.** The local ladder at 256 envs located the scaling gap:
the high-fidelity z-route alone costs ≈ 0.01 against plain PPO, body-grounded perception ≈ 0.09, and a wider network
recovers none of it. Ruled out: reflex steps corrupting the action map (≤ 0.2 % of steps mis-mapped in a trained agent).
Found: the one-contact memory remembers a contact at 30 % of itself (math/13 §2b). Decisions: (3) the bias-corrected
memory (`first_full`) in every diagnostic arm with belief tables, and one arm with the old memory (`diag_ground_ema`,
prediction G5) to isolate it — 9 arms × 4 seeds; (4) G3's statistic is the after-first-contact rate of the live agent
against the same agent with its memory frozen (the before-rate is 0 by construction); (5) the queue scripts size their
parallelism from GPU memory (`auto`, 5 GB per run, at most 20), which is what `remote_queue.sh` passes by default.

**Framing note (2026-10-01).** A System 1 / System 2 framing was written here and withdrawn the same day at Dawit's
direction: that split by speed is what dual-system robot models already use (GR00T N1, Helix). Superseded by ADR-E46.

---

## ADR-E46 — Emotion and memory in parallel (2026-10-01)

**Status.** Accepted (Dawit: "rather than sys1 and sys2 — which is similar to what gr00t n1 uses, i think emotions and
memory need to go in parallel"). Math: `Step 1/math/14_parallel_emotion_memory.md`. **Batch run 2026-10-01 (OBS 5.43):
P1 parity PASS in both worlds, P2 PASS, P3 double dissociation PASS (both worlds, 4/4 seeds), P4 PASS within the agent
(training without the link largely compensates), P4b PASS, P5 half (plain PPO adapts to trained-on flips through
recurrence).**

**Context.** The serial gut (ADR-E45: memory reaches action only through z) learned from one burn but lost level
(OBS 5.42: −0.345 vs plain PPO −0.267, one seed); the same memory handed straight to a plain actor kept plain's level
(−0.277) and learned from one burn. A fixed-rate memory needs about 7 contacts to re-learn a changed meaning, and avoided
beliefs stay wrong (OBS 5.5). In the brain, emotional and factual memory are separable and interact both ways
(Bechara et al. 1995; McGaugh 2004; Phelps 2004).

**Decision.** (1) *Memory:* a Bayesian change-point observer per kind of thing (`mem_rule: bayes`): it believes a first
contact, averages consistent ones, re-learns a changed meaning in one contact, and learns each channel's noise;
perception and the gut read predictive means S·m (doubt). (2) *Two routes to action:* memory's per-move gut goes to the
actor directly and into emotion; interoception reaches action only through z. (3) *Links:* memory → emotion (gut,
surprise Ω); emotion → memory (per-row change rate q = σ(w·[h, z] + b), fitted by EM to memory's posterior change
probabilities, with no gradient into the emotion system). (4) *Raw perception:* consequence-only perception cost
≈ 0.07–0.10 (OBS 5.41/5.42); the body-grounded knowledge now lives in memory. (5) *Box batch* `run_queue_pem.sh`:
7 arms × 4 seeds in a stable and a flip world, with predictions P1–P5 (math/14 §5) and probes with lesions for the
double dissociation and for adaptation.

**Consequences.** ADR-E19 is narrowed: the body's *current state* reaches action only through z, while *knowledge about
objects* (memory) reaches it directly as well. Pillar 2 is kept in memory rather than in the perception encoding. If P1
passes, the foundation batch (E44) uses the parallel child. Deferred: replay prioritised by emotion (McGaugh 2004;
Schaul et al. 2016); reasoning as emotion-directed operations over memory; the grown child as caregiver.

---

## ADR-E47 — Test understanding as IDEA.md defines it (2026-10-01)

**Status.** Accepted (Dawit: "does it look like it's understanding the world like we said in IDEA.md?" → "sure" to the
test batch). Built, and run on the box on 2026-10-01 (OBS 5.49). Math and pre-registered predictions:
`Step 1/math/15_understanding.md`. Outcome:
- Trained children re-ground a recolour by visit 2 only when they perceive through felt memory (0.82 vs 0.38–0.47).
- Relabel is re-grounded by the parallel child (0.95).
- No PPO child recovers from a change never met in training (U2 ≈ −0.13 to −0.20).
- Need-driven risk is emotion-dependent (U3: +0.189 vs −0.019 with emotion off).

**Context.** The ADR-E46 batch showed IDEA §1(c) (one-contact prediction of what things do to the body) and emotion
revising memory (P4), but not §1(a) transfer to new surfaces or §1(b) changing a way that cannot reach the need; plain
PPO matched recovery from a trained-on kind of change (OBS 5.43). Criteria C1 (slow) and C4 (appraisal) fail for every
arm, and C2/C3 also pass for plain PPO's z.

**Decision.** A frozen-weight battery on the 28 trained ADR-E46 children (checkpoints pushed to the box, no retraining)
plus one new arm that also perceives through memory (pillar 2 on top of the parallel design): U1 transfer (a proper
recolour that keeps the self's appearance — the old B3 permutation could move the agent's own plane — plus relabel and
mirror, two visits), U2 a change never met in training, U3 `fire_cooks`, U4 the hidden-condition belief under lesions.
Runner `run_probes.py`; queue `run_queue_und.sh`; report `report_und.py`.

---

## ADR-E48 — MU: understanding by felt analogy; simulation first (2026-10-01)

**Status.** Accepted (Dawit: "so go"; goal ICML 2027 or NeurIPS 2027; "show my breakthrough in robotics … in sim, like
the TD3 paper"). Blueprint and pre-registered predictions: `Step 1/math/16_mu.md`.

**First box batch, 2026-10-01 (OBS 5.49).**
- MU-1 holds:
  - M0: it beats PPO trained on 4.9 M steps with zero training (stable −0.248 vs −0.292; flip −0.272 vs −0.396).
  - M1: one burn is learned (4.5 vs 18.4 repeats with memory frozen).
  - M3/P4: inversion recovery; the emotion → memory link adds +0.016 (t(3) = 12.7).
  - M4: the jump is what recovers a never-met change.
  - M5: dissociation.
  - U1: transfer to recoloured worlds (0.97 by visit 2).
- **M2 failed.** Analogy made the first approach to a never-seen hazard *less* careful (+0.04). Cause: the analogy
  prior's variance ignored the spread between disagreeing analogues; the fix is the exact mixture variance.
- MU-Bench:
  - M7 holds against visual analogy (first-try +0.35 on look-alike jars).
  - MU-2 v0 breaks 18% of jars (half by its own 5 N heft) and gives up on 9% after repeating forces that had already
    slipped.
  - RL² trained on 3,000 objects is safer and eventually more successful.
  - Fixes in MU-2 v1 (OBS 5.49 "Next"): hard within-object physics bounds, a gentle 3 N heft, and "explore the
    reversible, fear the irreversible".

**Amendment 2026-10-02: MU-Bench physics v1 and MU-2 v1 (OBS 5.50).**
- **Physics v1.** The gripper's finger contact flickered (0 ↔ 8 N under a 3 N command), which caused the spikes and
  sags behind most v0 breaks and false heft slips. v1 adds a 2 mm contact margin, closes until both fingers touch, and
  uses impratio 1. Grip now tracks the command (peak/F 1.0–1.3).
- **MU-2 v1** adds:
  - certain within-object physics;
  - a 3 N heft read by "airborne";
  - fear of the irreversible (upper 90% bound on P(break), posterior draws for P(hold));
  - a finite-horizon plan over its own remaining attempts instead of v0's fixed slip value;
  - analogy by essence (feel connects different-looking things, weight 0.25);
  - the RL baselines' costs.
- **MU-1** uses the exact mixture variance in its analogy prior. M2 is run in fixed hazard regimes.
- All claims about v1 use fresh seeds (MU-Bench 10–19, MU-1 4–7). The predictions V1a–V1f were written before the run
  (OBS 5.50).

**Context.** Dawit wants robots that understand the world like people — body, memory, emotion, experience, isomorphic
thinking (Hofstadter) — and manipulate well without massive training. He does not want PPO as the agent, nor a large VLA.
Steps E19–E47 built and tested a body, a one-contact Bayesian memory, an emotion system and their parallel organisation;
§0's other two parts — recognising the same pattern (analogy) and changing level when stuck (the jump) — were never built.

**Decision.**
1. *Name:* the model family is **MU**, after the MU-puzzle in *Gödel, Escher, Bach* (stepping outside the system).
2. *MU-1's new parts:*
   - felt similarity, trained so that distance predicts felt difference;
   - an analogical prior for things never touched;
   - structure mapping with slippage (Gentner; Copycat);
   - a learned meta-level jump (slip, switch, doubt, or call the parent) triggered by an emotional progress signal.
3. *Learning:* nothing but memory and emotion change at deployment. Small networks learn in a simulated childhood with a
   parent. PPO is not the agent; reinforcement is used only for the few meta-decisions.
4. *Evidence, simulation first:*
   - the grid, for mechanisms and lesions;
   - **MU-Bench** in MuJoCo, for manipulation with hidden physical properties, using parameterised movement schemas and
     standard baselines (SAC/TD3, PPO, RL², episodic control) over at least 10 seeds;
   - a low-cost real arm as a bonus.
5. *Plan* to ICML 2027 with go/no-go points (math/16 §6); NeurIPS 2027 is the fallback.

**Consequences.** IDEA.md opens with MU; the parallel emotion–memory child becomes MU's tested foundation. The
understanding battery (E47) is MU's first evidence for §1(a)/(b). The novelty claims wait for the literature check
(Copycat, structure mapping, Schema Networks, episodic control, tactile property inference, affect-modulated learning).

---

## ADR-E49 — The whole mind: neural substrate with brain-like learning rules; self, concepts, structure, words (2026-10-02)

**Status.** Accepted (Dawit: "shouldn't we use neural nets … as like our brain?"; "okay, but make sure … the agent really
understands the world and has human-like reasoning … to know itself, know the world"). Design: IDEA.md "The whole mind";
math/16 §7.

**Context.** MU-1 (grid) has no neural networks and matches PPO's level after ~500 steps of life (OBS 5.46), but it gets
perception for free from the grid's symbolic view. It lacks a self-model, concepts, relational reasoning and words.

**Decision.**
1. *Substrate.* Neural networks where the brain learns slowly: senses, felt similarity, body and world model, emotion's
   state. One-shot Bayesian memory writes over learned embeddings, where the brain learns fast (hippocampus). Emotion as
   neuromodulation of plasticity and boldness. No end-to-end giant network.
2. *Four abilities, each with a test:* knowing itself (learned body schema, calibrated competence, agency, self-watching);
   concepts (kinds by essence, formed and split by surprise); reasoning by structure (relations, mapping, chaining in
   imagination); words grounded in feeling (the parent names kinds).
3. *Staging:* MU-1 grid (now); MU-2 on MU-Bench with self and concepts (the ICML paper); MU-3 with structure and words.

**Consequences.** The paper's claims stay at what is tested. "Better than a smart human" is a direction, not a claim.

---

## ADR-E50 — MU-Bench v2: a richer world for the paper (2026-10-07)

**Status.** Accepted (Dawit: "keep improving as you said"). Design; implementation in progress. Physics v1 and MU-Bench v1
stay unchanged for reproducibility.

**Context.** On MU-Bench v1, MU-2 v2.3 passed every pre-registered prediction (OBS 5.57). The weakest point a reviewer will
raise is the size of the world: one action (grip force, 7 levels) and 9 families with one look-alike pair. The paper's
claim, that a mind built from memory, concepts, analogy by feel and fear of the irreversible understands objects with
little experience, needs a world where:
- the right action is a COMBINATION of choices;
- several look-alike pairs test feel against looks;
- some objects need careful handling.

**Measured, physics v1** (single grasps, OBS 5.59):

| | slow lift (0.08 m/s) | fast lift (0.3 m/s) |
|---|---|---|
| minimal holding grip, brick | 8.5 N | 10 N |
| minimal holding grip, dumbbell | 8.5 N | 10 N |
| peak squeeze / command | ≈ 1.00 | ≈ 1.15 |

So a slow lift has about a 30% safety margin on heavy, fragile things, at the price of time.

**Decision. MU-Bench v2:**
1. **Actions: grip force × lift speed.**
   - Forces: 3, 4, 5, 7, 8.5, 10, 12, 14, 17, 20, 25, 30 N.
   - Speeds: slow 0.08 m/s and fast 0.3 m/s; 24 grasp actions plus the gentle heft.
   - Time cost: fast attempt 0.05, slow attempt 0.08, heft 0.03.
2. **Look-alike pairs with opposite needs (M7 replicated three times):**
   - full vs glass jar (v1);
   - full vs EMPTY can: the empty can crushes at about 4–6 N, the full one needs about 7 N;
   - plastic vs GLASS bottle, both about 1 kg: the glass one breaks around 11 N, so only a slow, moderate grip works.
3. **Careful handling:** the glass bottle (heavy and fragile) is the family where force and speed must be chosen together.
4. **Never-seen families (analogy by essence):** a wine glass (light, very fragile) and a kettlebell (very heavy, robust).

**Agents.**
- **MU-2** extends its innate physics sense to speed: "a slower lift needs no more grip than a faster one" and "squeezes no
  harder". It keeps everything else: concepts, past cases, feel first, fear of the irreversible.
- **RL baselines** get the same 25 discrete actions. TD3 gets continuous force and speed plus the heft gate.
- **Protocol, metrics and pre-registration** are as in v1: fresh seeds, online AUC, evaluation curves, final scores,
  ablations.

## ADR-E51 — External benchmarks: CausalWorld, THE COLOSSEUM, Continual World (2026-10-08)

**Context.** MU-Bench (the suite) is this project's own. MuJoCo is standard, but the tasks are not. Dawit asked for
established, difficult manipulation benchmarks, including changing-world ones, and chose to do **CausalWorld, THE
COLOSSEUM and Continual World** (later; LIBERO after MU-3 has perception and planning). MU is Dawit's idea; this records
how it will be put to others' tests.

**What MU-2 needs everywhere.**
- MU-2 is a decision layer: it chooses the PARAMETERS of motor schemas and learns from what an attempt felt like.
- On a foreign benchmark it therefore needs:
  1. **motor schemas** for that robot: scripted controllers with one or two parameters (grip force, push speed or
     distance, lift height), as parameterized-primitive RL does on standard suites;
  2. **looks**: an appearance vector from the benchmark's state (object size, colour, shape where given);
  3. **felt signals** from its sensors: did it move, slip, lift, how hard did it resist;
  4. **the benchmark's own success criterion and reward**, scored as the benchmark's papers score them, with their
     published baselines where possible.
- No benchmark is changed to suit MU. Where MU-2 cannot act (long-horizon language goals), that is reported, not hidden.

**CausalWorld** (Ahmed et al., ICLR 2021; PyBullet, TriFinger; https://github.com/rr-learning/CausalWorld).
- **Fit:** interventions on block mass, size and pose and on floor friction, during training and testing, with curricula.
  That is MU's thesis.
- **Plan:**
  1. Tasks `pushing` and `picking`.
  2. Schemas: three-finger push at a chosen speed; pinch-lift at a chosen force.
  3. Protocols: (i) the paper's train/test generalization splits by intervention space; (ii) a changing world: interventions
     on mass and friction every N episodes. Baselines: the paper's PPO/SAC/TD3 numbers and SB3 runs.
- **Feasibility check:** `scripts/check_causalworld.sh` (separate py3.8 venv; the package dates from 2020–21).

**THE COLOSSEUM** (Pumacay et al., RSS 2024; RLBench/CoppeliaSim 4.1; https://robot-colosseum.readthedocs.io).
- **Fit:** 20 RLBench tasks under 14 perturbation axes, including **object friction and mass**. Current imitation models
  lose 30–50%.
- **Plan:**
  1. The tasks whose difficulty lies in physical properties (friction/mass perturbations), with RLBench's motion planner
     as the schema executor and MU-2 choosing the schema parameters.
  2. Report success under each perturbation against the paper's models.
  3. Honest limit: COLOSSEUM measures zero-shot generalization of policies trained on unperturbed demonstrations; MU-2
     learns by living. The comparison must say so.
- **Feasibility check:** `scripts/check_colosseum.sh` (CoppeliaSim 4.1 + PyRep + RLBench at the commit COLOSSEUM requires,
  headless under Xvfb).

**Continual World** (Wołczyk et al., NeurIPS 2021; Meta-World; https://github.com/awarelab/continual_world).
- **Fit:** CW10/CW20 are sequences of Meta-World tasks (hammer, push-wall, faucet-close, push-back, stick-pull,
  handle-press-side, push, shelf-place, window-close, peg-unplug-side), 1M steps each. The change is of TASK, not physics.
- **Plan:**
  1. Meta-World v3 (Farama; Gymnasium API) single-task environments in the CW10 order.
  2. MU-2's schemas per task family: reach-push, reach-press, reach-pull, pick-place.
  3. Measure forward transfer and forgetting as the paper defines them, against its SAC-based continual-learning
     baselines.
  4. Honest limit: MU's memory is about objects' physics; Continual World tests motor-skill transfer. A weak result there
     is informative, not a failure of the benchmark.
- **Feasibility check:** `scripts/check_metaworld.sh` (separate venv; the CW10 tasks in v3).

**Order.**
1. The three feasibility checks run on the next box beside the changing-world batch (OBS 5.69).
2. Then CausalWorld (best fit), COLOSSEUM, Continual World.
3. Each gets pre-registered predictions before its first run.

## ADR-E52 — MU's own architecture on CausalWorld: a body-and-world model used in imagination (2026-10-09)

**Context.** OBS 5.83 showed that CausalWorld's difficulty is learning motor control from scratch: scripted skills solve
it, so MU-2's schema-parameter layer (ADR-E51) would say nothing about understanding. Putting emotion inside PPO or SAC
was considered and rejected by Dawit: *"if we put emotion inside deep RL wont that break our idea?"*, *"we will be using
neural networks but not necessarily PPO or SAC"*, *"essentially we are making our own architecture"*. MU is Dawit's idea;
this records the architecture that implements it.

**Decision.** On CausalWorld, MU is built from IDEA.md's substrate (ADR-E49: "neural networks ... for the body and world
model used in imagination"), with no reward-trained policy, no policy gradient and no value function:
1. **Body-and-world model.** A probabilistic ensemble learns, from MU's own experience, how its nine joints move its three
   fingertips (the body) and how fingertips move the cube (the world). The world part is egocentric to the cube (cube
   frame, lengths in units of the cube's half-size), so what is learned about one place, angle or size carries to
   others.
2. **Imagination.** Acting is model-predictive control: thousands of finger plans per robot are rolled out inside the
   model on the GPU (cross-entropy method) against the task's own need (fingertips at the cube, the cube on its goal).
   A new goal needs no retraining.
3. **Feel.** Hidden physics (cube mass, floor friction, the fingers' own masses) is a felt context inferred online from
   how the world answers MU's touches (inference by prediction error), not given.
4. **Emotion as neuromodulation** (IDEA.md): surprise, i.e. prediction error beyond what the model expects, gates how
   strongly experience is written (plasticity of the felt context) and how boldly MU acts (risk aversion to model
   disagreement). A stall that the model does not explain triggers the jump: MU lets go and approaches anew.
5. **Curiosity** (IDEA.md, knowing itself: "explores exactly where its knowledge is thin"): in play, MU acts where its
   ensemble disagrees about the cube.

**Evaluation.** CausalWorld's own protocols P0–P11 for each task, run by CausalWorld's own protocol code
(`benchmarks.PUSHING_BENCHMARK`, `ProtocolWrapper`), 200 episodes per protocol, scored by its metrics (mean last
fractional success; full and last integrated fractional success). MU learns only in space A; space B is never seen
before testing. Baselines: the paper's PPO/SAC/TD3 under its three curricula, and reproductions on the same simulator
bridge where needed. Tasks in order: pushing, then picking, pick-and-place and stacking (dexterity).

**Consequences.** Simulators run as Python 3.8 worker processes (`step1/external/cw_server.py`) driven from the Python
3.12 GPU learner (`cw_client.py`); the architecture is `step1/external/cw_mu*.py`.

**Direction (Dawit, 2026-10-09, for every session from here on):** *"make sure our idea is the best, most efficient, and
intelligent from our IDEA.md and understand the world the best!!"*. Every version of this architecture is judged on
three axes:
1. **Best:** CausalWorld's protocols against the published PPO/SAC/TD3 agents, then the dexterity tasks (picking,
   pick-and-place, stacking2).
2. **Most efficient:** in samples and in compute (imagination must use the GPU well).
3. **Most intelligent by IDEA.md:**
   - each of IDEA.md's parts present and shown by a lesion: body as meaning, one-shot felt memory and analogy, emotion
     as neuromodulation, imagination, knowing itself, concepts, reasoning by structure, words grounded in feeling, and
     the parent raising the child across generations;
   - understanding of the world measured directly: prediction in never-seen worlds, the felt context decoding the true
     hidden physics, the effects of interventions.

## ADR-E53 — Emotion that emerges on the robot: a body MU can lose, a parent who answers, limited time to think (2026-10-11)

**Supersedes ADR-E52 point 4** ("emotion as neuromodulation"). The rest of ADR-E52 stands, including no reward-trained
policy, no policy gradient and no bootstrapped value function. Specification: `Step 1/math/17_emotion_on_the_robot.md`.

**Context.**
- Dawit, 2026-10-11: *"i thought emotion would appear through parent-child and its own interaction with its environment,
  given a sense of death, and more sophisticated emotions will arise from there"*; *"for emotions, we may need to
  develop so there may be no GT as this is completely new"*; *"yes, and make it the best, and emotions i think is quite
  important"*.
- He is right, and it is IDEA.md §0: emotions are not designed in, but emerge from (1) a body that can be lost, (2) a
  shifting world, (3) a parent through a narrow channel, and (4) limited time to think.
- The grid-world line built that and it paid: P1–P4 (OBS 5.43), honest distress where someone answers (OBS 5.30), and
  anxiety on a polished table (OBS 5.81: falls 6.27 → 3.57 for emotion as a whole).
- On CausalWorld, the implementation instead coded four designed rules with emotion names (surprise, arousal, caution, a frustration
  timer) and none of the four pressures. The robot cannot be hurt, cannot die, has no parent, and thinks for free.
  Result: +0.006 [−0.004, +0.017] (OBS 5.113).
- This was a shortcut toward benchmark numbers that departed from the thesis, and it should have been flagged as one.

**Decision.** On CausalWorld, MU's emotion is grown, not coded.

1. **A body MU can lose.** It lives inside MU; CausalWorld and its metric are untouched.
   - **Energy:** spent by effort (joint torques) and by thinking (imagined transitions); restored by food, which is the
     cube on its goal.
   - **Wear:** per finger, from forces beyond comfort and from impacts; heals at rest. Pain is lost capacity: a worn
     finger is weaker (math/01).
   - **Death** comes at zero energy or full wear, with no penalty term (math/02).
   - The body carries across the episodes of a life. Every test episode starts from the same standard body.
2. **Emotion is MU's learned forecast of its own body** (allostasis). A recurrent affect system with an 8-dim bottleneck
   z (two fast dimensions, six slow: feelings into moods) is trained only to predict the body's future: drive at 1, 10,
   50 and 250 steps, wear onsets, death.
   - It reads interoception, the body's and the world's prediction errors separately, promised-against-given progress,
     its last mental act, the parent's message and age.
   - Nothing labels a feeling. What z comes to encode, and which situations move it, emerge.
3. **Emotion is used where its use is learned, not coded.**
   - **(a)** Imagination values plans by what they would do to the body (an interoceptive head on the world model). By
     the drive's convexity, hunger raises the value of success and of thrift, and wear makes force expensive.
   - **(b)** Mental acts, every 10 steps: how much to imagine (costs energy), how bold or curious, how plastic the felt
     context, whether to hold (a persistent full grip: the OBS 5.114 fix, now switched on by emotion), whether to call
     the parent, whether to let go.
   - The knobs are designed, as neuromodulator systems are; when to turn them is learned by predicting what MU's own
     mental acts did to its body. Fear of dropping, if it appears, will be learned from drops, not written in.
4. **The parent** (math/10 carried to the robot).
   - The child's call costs it energy and reaches the caregiver as one bit plus the child's age.
   - The caregiver feeds, soothes, or guides the child's hand through a skill. In generation 0 the guide is
     CausalWorld's grasp program for picking (learning only, never test); after that, the grown MU.
   - Care costs more as the child ages, so weaning is learned.
   - From generation 1, the parent's own forecast of the child's scene reaches the child as one number (social
     referencing).
   - Children are born fresh; nothing is copied.
5. **A shifting world.** In learning only, CausalWorld's do-interventions change mass, friction and the fingers' own
   masses in the middle of an episode.

**Alternatives weighed.**
- **Keep the designed modulators and tune them:** rejected. It is not the thesis, and it measured +0.006.
- **Train the affect system with PPO, as in the grid world:** rejected. Dawit ruled out deep RL inside MU on
  CausalWorld (ADR-E52: *"if we put emotion inside deep RL wont that break our idea?"*). Here every learned part learns
  by prediction.
- **Evolve the affect system across generations** (fitness = lifetime drive): kept for later. One generation is a
  1.5-hour life, too slow to be the main learning rule.
- **Supervise emotions with labels or hand-made appraisals:** rejected. There is no ground truth, as Dawit says;
  evidence must be functional.

**Why this design.**
- Each of the four pressures has a concrete, measured place in the robot, and the grid-world mechanisms that worked
  (drive-reduction math, capacity-as-pain, the co-regulation dyad, the slow bottleneck) carry over unchanged.
- It gives emotion something the planner does not have: the body's stakes and the cost of thinking. Where MU's emotion
  paid before (OBS 5.80–5.81), it paid on a change that was shared, detectable and irreversible.
- It joins the two open problems:
  - picking needs a grip that persists (OBS 5.114), here switched on by fear of dropping;
  - "emotion must buy performance" (the publication goal) is tested where needs truly differ: familiar against
    never-seen worlds, pushing against holding.

**Evaluation** (math/17 §5; thresholds frozen in OBS before the first run). There is no ground truth, so every claim is
functional.
- **A. Emergence:** slow moods; valence beyond current interoception; appraisal-triggered change; causal clamps.
- **B. Use:** lesioning z lowers pushing (more in space B) and picking.
- **C. It pays:** at equal compute, ≥ +0.02 pushing overall and ≥ +0.04 in space B, or the same score at ≤ 60% of the
  compute; picking ≥ 0.15.
- **D. The falsifier:** with an invulnerable body, A and B fail.
- **E. The parent:** calls only where someone answers; weaning; children lift after the guided hand.
- **F. Generations:** raised by a grown MU, children learn faster.
- **G. Richer emotions as signatures:** anticipation of drops, persistence when fed, curiosity where novel but safe.

**Decision points for Dawit.**
1. The forecast of future drive is functionally close to a value. It is learned by direct prediction of the body's own
   variables (no reward, no TD), and it never picks a motor action. Is that within ADR-E52?
2. Food comes from task success (the goal is where food is). It is the only link from the task to the body.
3. In generation 0 the caregiver's guiding hand for picking is CausalWorld's own program, declared and used only in
   learning.

**Cost.** S0 is implementation and unit tests on the Mac (no box). Then S1 calibration (~45 min box), S2 generation 0
with all tests (~3 h) and S3 generation 1 with the invulnerable control (~3 h). Each stage is judged before the next is
paid for.

**ADR-E53 amendment (2026-10-11, before any implementation): memory in parallel with emotion** (math/17 §8). Dawit:
*"we are doing innovative boundary, and i hope emotions emerge and develop further with memory from IDEA.md to make our
robot extremely good at manipulation."*
- The design gains IDEA.md's other half: one-shot episodic memory of what each touch did to the body. Write strength is
  set by emotion. Records cluster into felt kinds (concepts), updated by the change-point rule of math/14.
- The links run both ways, as in MU-Bench's foundation:
  - memory sets the grip before a lift (anticipatory grip, Johansson & Westling 1984);
  - memory's gut feeling and surprise feed emotion, so anticipation can grow;
  - emotion sets memory's doubt after a betrayal.
- Emotions are expected to develop with memory: core affect, then object-specific feelings, then social trust, then
  moods.
- Added predictions M1–M5: one-shot learning from a drop, anticipatory grip, a double dissociation on the robot, emotion
  telling memory, development with age.
- No prior work combines these on a robot benchmark, so the claim is the synthesis, guarded by the frozen predictions
  and by CausalWorld's own protocols.

**ADR-E53 decision points resolved (Dawit, 2026-10-11: "yes yes yes").**
1. The learned forecast of the body's future drive is within ADR-E52. It is learned by direct prediction of the body's
   own variables, uses no reward and no TD, and never picks a motor action.
2. Food comes from task success: the cube on its goal feeds MU.
3. In generation 0 the caregiver's guiding hand for picking is CausalWorld's grasp program, used in learning only and
   never at test.

S0 (implementation and unit tests on the Mac) begins.

**ADR-E53 note (2026-10-11, S3 prepared during S2): how the grown MU raises generation 1** (math/17 §4; code
`cw_mu4.Parent`, `cw_life5.py --parent`, `run_queue_cw5_s3.sh`).
- **The parent watches every child's scene as if it were its own.** It uses its own world model, felt context, memory
  and emotion, with its own body sated and whole: it never feels the child's body. What it sees of the child is the
  visible hand: the grip commanded and the progress the child is heading for.
- **Social referencing is a look.** A call opens a look for one decision period (10 steps). While the child looks, it
  hears 1 + 10 × the parent's forecast of its own drive 10 steps ahead in that scene. Otherwise it hears 0, so silence
  is a common input, and at test (no parent) the child is in a familiar state, not a broken one.
- **The guiding hand is the parent's own planning**, for the guided children only, with the mental acts its emotion
  chooses, in both tasks. CausalWorld's grasp program is no longer used.
- **The caregiver's decision rule is unchanged** (relief learned from its own record against a care cost that rises
  with age), and it starts with no record. The generations differ only in the parent.
- **Nothing is copied.** The child's world model, emotion, memory and body sense start fresh, with the same seeds as
  generation 0, so F is a paired comparison.
- **Measurement.** Generation 1 is tracked after every round. F passes if it reaches generation 0's consolidated
  tracking by round 4 of 6 or earlier (≤ 75% of the practice), without consolidation.
- **The falsifier (D) runs alongside**: generation 0's life with an invulnerable body (no death, no wear, free
  thinking), tested with the same standard body as every other arm.

**ADR-E53 amendment (2026-10-12, before the S2 rerun; OBS 5.121): calls made honest, acts valued over the life's time
scales.** The lost life (OBS 5.120) showed sated children calling on most steps, and the reason was in the design.
- **Costly signalling had been derived wrongly** (math/10 §3, carried into math/17 §4). With a fixed feed, the call's
  cost and the feed's benefit are both energy, so convex drive cannot separate the needy from the sated. Now:
  - a call is one bit at a decision, costing 0.10;
  - a feed is a meal the child eats to its own hunger, half its deficit;
  - so the benefit grows with need and the cost does not, and the caregiver's weaning moves the line where calling
    pays;
  - the caregiver's chance care fades as it comes to know children of an age.
- **Mental acts are chosen on the body's forecast averaged over 10, 50 and 250 steps**, not 10 alone. Thinking's cost
  is immediate, but its use (food from success) comes later.
- **Hold grips at 8 mm** (OBS 5.114's lifting grip), and **picking's food breaks even at success 0.03** (deaths had
  run above the 5–20% target).
- The predictions stay as frozen.


**ADR-E53 amendment (2026-10-12, after S2; OBS 5.125–5.126): a metacognitive feeling, and memory only from its own
hand.**
- S2 grew an emotion that forecasts the body (A2), moves every mental act (A4), and is used: lesions cost pushing
  0.04–0.05. But it was thrifty, and the thrift cost score in unfamiliar worlds (C1 failed). It thought less where it
  was failing: a scarcity trap.
- **Decision:** emotion also feels how unsettled its own plan still is: what the last round of imagination still
  gained, the marginal value of thinking more. Thinking where it pays can then be learned from the mind's own state,
  which carries over to new worlds. The body's prices are unchanged.
- **Decision:** a touch held by a guiding hand writes no grip into memory. Memory had learned grips that never held
  anything, and hurt picking.
- Alternatives set aside: cheaper thinking, or food worth more for novel success. Both change the body's prices to
  favour the benchmark, rather than letting emotion see what it was missing.

**ADR-E53 amendment (2026-10-16, during the S2 resume; OBS 5.142): act values read whether someone is there; a rule
competitor.**
- **Finding.** Grown and alone at test, emotion called for the parent on 74% of its decisions. That cost 0.55 energy
  per episode, more than twice its basal metabolism, and starved robots on the hard protocols.
  - Its learned worth of a call barely differed with or without the parent, and was highest when sated.
  - Cause: the heads read only z, and z did not carry presence, so a call's worth was averaged over both cases.
- **Decision: the heads read z and one bit, whether someone is there to answer** (`Affect(nc=1)`).
  - An act's worth depends on whether it can be answered at all. Presence is perceived, not felt. Everything else
    still passes through the 8-dim bottleneck.
  - New lives grow this way.
  - Generation 0 is refit on its own life record:
    - heads only, starting exactly where they were;
    - its feeling (GRU, z) unchanged;
    - so the fixed arms' finished tests stay valid.
- **Decision: a rule competitor** (`rule_acts`, the `rule` test arm). The same mind sets its mental acts by a plain rule
  on the same body signals:
  - deep thinking while energy ≥ 0.5;
  - a call only when hungry and someone is there;
  - a hold while two or more fingertips touch the cube.

  The thresholds were set before any test. It asks whether emotion is more than a sensible rule, the first thing a
  reviewer will ask.
- **Alternatives set aside:**
  - **Masking calls at test.** It hides the flaw instead of fixing it.
  - **More self-experiments in life.** The heads could not represent the dependency at all, so more data would not help.
  - **Adding each act's known bodily cost to its forecast (an efference copy).** Kept for later, if precision rather
    than structure turns out to limit the act values.

**ADR-E53 amendment (2026-10-16, after the box; OBS 5.145-5.149): a call works only through someone who hears it;
emotion acts on confident evidence; more evidence early.**
- **A call's certain cost is counted exactly, and what it brings is gated by someone being there** (`Affect(eff_kc)`).
  - In six refits, no call to an empty room.
  - A structural fact about social acts, not a task rule.
- **Safe policy improvement** (`safe`). A grown MU leaves an act's default only when its heads, a committee of fits,
  agree another option is better beyond their spread.
  - Why: a committee of five refits beat fixed by only +0.025, and a single refit by up to +0.068, depending on the fit.
    Emotion should lose to its default only by chance, and keep the gains the evidence is sure of.
- **More self-experiments early** (`q_exp_young`). A newborn's acts are randomized trials more often, decaying with
  age, because act values were too weakly fixed by one life.
- The **face-normal grip** and the **slip reflex** were tested and refuted; they are not adopted.

## ADR-E54 — One mind for any task and any robot (2026-10-16, proposed)

**Dawit:** *"i dont want to fine tune or restrict my algorithm so much that it works on specific tasks. it should be
genrealizable to any task, any robot no?"* (also: *"make MU the best ... where are the other benchmarks like PnP and
other complex manipulation? how can we do that?"*).

**Context:**
- MU v4 works on pushing and transfers zero-shot to stacking2 (0.421 vs the published 0.330), but it is tuned per task:
  two mind configurations, one-cube perception, a designed grip synergy and approach-anew, per-task food rates, and the
  parent's scripted grasp.
- Picking's configuration costs pushing 0.1 (OBS 5.148).
- Picking is 0.05 and pick-and-place 0.003: the grip fails under load, and the world model knows no wall.
- Emotion's act values are too weakly fixed by one life (OBS 5.147-5.148).

**Decision, in order:**
1. **Object-centric perception and world model.**
   - MU sees any number of objects from the task's own description of its observation, each movable or fixed. A wall
     is a fixed object; stacking is two blocks and two goals. No per-task adapter.
   - The world model is shared across objects: each object's next state from its own, the hand's relative to it, and
     the others' (an interaction network).
   - The planner's goal cost matches goals to objects as CausalWorld scores them (any block in any goal box).
2. **A grip learned, not designed.**
   - A play phase with randomized masses and frictions, so the world model learns how held objects slip under load.
   - Imagination then finds grips that hold.
   - The designed grip synergy, approach-anew and the slip reflex give way to what is learned.
3. **One configuration for every task.** Planning settings chosen once, on a development set of tasks, and frozen.
4. **A general food rule.**
   - Food scaled from the agent's own running success, so it breaks even at its typical success in any task.
   - No per-task constant.
5. **Development with the parent.**
   - One life grows through a curriculum of tasks (reach, push, pick, pick-and-place, stack) as it masters each.
   - The parent's guiding hand is a grown MU's own plan, not a scripted program.
6. **Reliable act values.**
   - A committee across lives (several generation-0 lives pooled), safe improvement on top.
   - Each act judged at the timescale its effect arrives.
7. **Any robot.** After CausalWorld's four tasks, Meta-World (MT10, then ML45; a Sawyer arm) with the same
   configuration. TD-MPC2 and DreamerV3 report there.

**Consequences:**
- The claims become "one mind, one configuration, many tasks and robots", and emotion's role is tested where change
  and novelty are.
- That is where it showed: stacking2's lesion +0.077, the shift interaction +0.038 not shown.
- Cost:
  - roughly a week of engineering, items 1-5;
  - 1-2 box-days for the lives;
  - Meta-World 2-3 days and about 1 box-day.
- Order for ICML (about Jan 22, 2027): items 1-6 on CausalWorld's four tasks. Meta-World for NeurIPS.

**Alternatives set aside:**
- Per-task adapters and designed motor skills, including the face grip and the slip reflex, both refuted: they patch
  benchmarks and violate the principle.
- A reward-trained policy in place of emotion: it would no longer test emotion.

## ADR-E55 — MU thinks: isomorphic thinking, felt memory and emotion choose the action (MU-3; 2026-10-17, proposed)

**Dawit:** *"we need to make robots think, so any manipulation is possible ... intelligence is formed through isomorphic
thinking, emotions, and memory — as in IDEA.md ... use standard benchmarks and compare with SOTA like 2026 algorithms ...
very relevant to robotics"*; *"reviewers may ask, how do we measure it understands the world, it knows and emotions help
it navigate?"*

**Context (OBS 5.151–5.152):**
- MU's world model predicts the physics, including of structurally similar tasks it never saw, and it knows its body. Emotion pays (+0.055 on fresh worlds).
- But the general mind chooses actions by scoring about 6,000 random fingertip trajectories a step. It never lifted, because its play almost never lifted anything (0.9% of play episodes raised a block 5 cm).
- The failures are of thinking, not prediction. IDEA.md's MU acts differently: it feels a few candidate movements by analogy to felt experience and chooses the one that feels best, and it jumps when stuck.

**Decision (design: `Step 1/math/18_mu_thinks.md`, with references):**
1. **Analogy proposes.**
   - Scenes become relational graphs from core-knowledge relations.
   - Episodes are written once into a felt memory, as sentences of action phases bounded by contact events.
   - Retrieval is MAC/FAC; structure mapping with slippage turns recalled episodes into candidate plans.
2. **Imagination tests.** Each candidate runs in the world and hand models and is refined locally (sample, simulate, update): about ten candidates instead of thousands of blind trajectories.
3. **Emotion steers.**
   - The gut feeling (recalled valence) prunes candidates; need weighs outcomes; confidence decides act, think, practise or call; safe deviation (κ 2) is kept.
   - Frustration sets the temperature of analogy (Copycat × locus coeruleus adaptive gain); extreme frustration is the MU jump.
   - Surprise sets learning rate and memory strength.
4. **Memory keeps and grows concepts.**
   - Schemas are induced by comparing two successes, so the motor vocabulary is learned, not designed (ADR-E54).
   - Sleep replay is prioritized by surprise × need.
5. **Acting by events.** Anticipatory parameters from memory (grip from felt weight); corrections at mismatched contact events.
6. **Any robot.** Event sentences are body-free; each robot's learned hand model executes them (TriFinger → Sawyer → Franka).
7. **Shown, not claimed.** Pre-registered tests:
   - understanding (U5–U9: prediction across isomorphic tasks, counterfactuals, violation of expectation, hidden causes, never-seen tasks);
   - knowing itself (K1–K4: meta-d′, knowing what it does not know, self vs world blame, faithful explanations);
   - emotion's role (E1–E5: lesions, dose–response, appraisal signatures, somatic markers, where it matters);
   - predictions T1–T8 and falsifiers.

**Consequences:**
- The paper's claim becomes **"a robot mind that thinks: under 1M parameters, learning manipulation from a handful of experiences by analogy, memory and emotion"**, tested on Meta-World (against SEAR 2026, SimbaV2, TD-MPC2, DreamerV3, SAC; ML45 against RL² and PEARL), on CausalWorld (against the published best of nine) and on MIKASA-Robo (memory).
- About 14 weeks to ICML. Week 1 on CausalWorld; Meta-World from week 4.

**Alternatives set aside:**
- A goal-conditioned policy and value from play (TD-MPC2- or Dreamer-like). IDEA.md rules out "a policy plus a value function", and it would not test analogy.
- More or longer random search: OBS 5.152 showed longer blind horizons do worse.
- Designed motor skills (ADR-E54).

## ADR-E56 — Validate MU as the learning-algorithm papers do, on as many standard simulators as possible (2026-10-19)

**Dawit:** *"learning algorithms (TD3, SAC, DreamerV3, TD-MPC2, SimbaV2, and 2026's SEAR and WIMLE) — follow them, and use
the standard simulators as many as we can to validate our super intelligent MU."*

**Decision:**
- **The practice.** MU follows the practice those papers share:
  - one configuration for every task (DreamerV3, TD-MPC2);
  - several seeds, five or more;
  - learning curves at fixed step budgets;
  - IQM with stratified bootstrap confidence intervals and performance profiles (rliable: Agarwal et al., NeurIPS 2021);
  - the strongest published baselines on each benchmark (2026: SEAR, WIMLE, SimbaV2, TD-MPC2, DreamerV3; SAC and TD3 as classics).
- **The simulators,** in order of how directly MU's claims apply:
  1. CausalWorld (TriFinger; under way);
  2. Meta-World (Sawyer, a 2-finger gripper; 50 tasks, ML45 for never-seen tasks);
  3. ManiSkill3 (Franka);
  4. OGBench manipulation (learning from reward-free play, then goals);
  5. MyoSuite hands, then DMControl and HumanoidBench (any body: MU's core without grasping).
- **Interfaces only.** Each simulator gets an adapter that reads the robot's own state and the objects from the simulator's observation (as `cw_objects` does for CausalWorld). No task-specific behaviour (ADR-E54).
- **MU's own measures on top:**
  - learned parameters (MU under 1M);
  - tries to master a never-seen task;
  - recovery when physics changes;
  - lesions of memory, emotion and analogy (math/18 §3).

**Order:** MU must first hold what it lifts on CausalWorld (OBS 5.154). Then Meta-World for ICML. ManiSkill3, OGBench and MyoSuite after, and DMControl/HumanoidBench for NeurIPS.

## ADR-E57 — MU-3 feels: MU v4's body, emotion and safe mental acts steer MU-3's thinking (2026-10-19)

**Dawit:** *"is there anything to fix or anything to make our idea better?"* Then, to starting with emotion in MU-3: *"sure"*.

**Context:**
- MU-3 thinks by analogy, imagination and events (ADR-E55, OBS 5.154–5.155). Its "emotion" so far is designed: surprise is counted, and frustration warms thought after 40 steps without progress.
- MU v4's emotion is grown, not designed. A body MU can lose, an affect system trained only to forecast that body, and mental acts chosen by those forecasts. Leaving its habit only on sure evidence bought +0.055 on pushing, confirmed on fresh worlds (OBS 5.149–5.152).
- IDEA.md: intelligence from isomorphic thinking, emotion and memory together. MU-3 had the first and the third.

**Decision** (`Step 1/step1/external/cw_mind3.py`):
1. **The same body** (MU v4's `Body`, its calibrated constants): energy spent by effort and by thought, food from success, wear from squeezing too hard, death. Thought costs the same energy per imagined member-step as in MU v4. MU-3 imagines about a hundred times less, so thinking is nearly free; that is a finding, not a choice.
2. **The same kind of feeling, grown anew.** MU v4's `Affect`:
   - a GRU with an 8-dim bottleneck (2 fast, 6 slow);
   - heads that forecast drive at 1/10/50/250 steps, wear onsets and death, factorized over the acts;
   - a committee of bootstrap refits;
   - the call's certain cost counted exactly;
   - whether someone is there as the heads' context.
   It is trained from MU-3's own life, never carried over from MU v4, whose knobs turned other things.
3. **What it feels** (47 inputs): MU v4's 36, with MU-3's equivalents where the minds differ. Surprise is the hand and world models' error beyond their spread. Progress is against the imagined end. The plan's unsureness is its world-model members' disagreement. Memory is the gut of this block's grips and the squeeze it needed. Then MU-3's phase of action and its felt events (slip, twist, drop, stuck).
4. **The knobs it turns every 10 steps** (designed, as neuromodulator systems are; when to turn them is learned):
   - think: breadth and depth of the next thought (2×1 analogs and variants, 30 steps imagined | the habit 4×3, 60 | 8×5, 100);
   - risk: bold, neutral or cautious, in imagination (seek or avoid what the world models disagree on) and in the body (fast and light, or slow and firm: Coombes et al. 2006; Carpenter et al. 2001);
   - plast: how strongly felt events are written (Behrens et al. 2007; McGaugh 2004);
   - commit: keep the plan through stalls;
   - social: call the parent;
   - jump: think again now, hotter (the MU jump as a chosen act: Aston-Jones & Cohen 2005).
   The habit [1, 1, 0, 0, 0, 0] is MU-3 exactly. Acts leave it only where the committee is sure (κ 2: Laroche et al. 2019).
5. **The life** (`scripts/cw_think_life5.py`):
   - 64 robots × 6 rounds × 4 tasks, CausalWorld's P10/P10d (space A) with seeds from 7,000,000;
   - mid-episode shifts of mass and friction;
   - a parent who feeds or soothes, never guides, and is away 30% of the time;
   - experiments flagged, so they alone teach what an act does;
   - food per task by the break-even rule, set by the first round (the same rule for every task).
6. **The benchmark test body is felt, never obeyed** (`TestBody`). The hand is CausalWorld's, as the published agents' is, so the benchmark measures the mind.

**Pre-registered** (2026-10-19, before any MU-3 life):
- **E1-MU3: emotion buys performance.** Pooled over every protocol of the four benchmark tasks (47 protocols × 20 worlds, paired by world), emotion − fixed > 0 with its paired 95% bootstrap interval above 0, and no task worse than fixed by more than 0.02.
- **E1b: it is the feeling, not having knobs.** Emotion − z_mean > 0 likewise (the same acts, chosen from the feeling held at its mean).
- **The habit for the life:** `pick_habit5.py`'s rule on the A/B of OBS 5.156's two fixes. An arm is eligible if it gains at least 0.02 over v8 on the mass protocols and loses no more than 0.02 on any task's P0; the largest eligible gain is chosen, else v8.
- **Falsified if** emotion − fixed ≤ 0, or it gains only where z_mean gains as much.

**Alternatives set aside:**
- Reusing MU v4's trained affect. Its acts turned other knobs, and its inputs differ.
- A learned policy over the knobs: IDEA.md rules out a policy plus a value function.
- Designing when to turn the knobs: the rule of thumb MU v4's emotion beat (OBS 5.142).
- Keeping only the designed frustration timer. It stays as the habit; emotion modulates it, never replaces it unseen.

## ADR-E58 — The ICML 2027 paper: what it must show, and the plan to show it (2026-10-20)

**Dawit:** *"im planning for ICML, make it as specific and very deep and make sure that it shows our new intelligence
architecture is a breakthrough and completely understand the world like a human without super mega big parameters."*

**Decision** (the plan: `docs/ICML2027_PLAN.md`, every published number read from its source on 2026-10-20):
1. **The claim.** "Human-like" is claimed only as five signatures from the human literature, each a pre-registered
   test with a control and a threshold:
   - surprise at impossible events;
   - a weight anticipated after one lift;
   - knowing when it will fail (meta-d′; we found no prior report of it for an RL agent);
   - transfer from two compared cases;
   - new problems in a few tries.
   Not "complete" understanding (IDEA.md: human-like in kind, shown step by step).
2. **Three robots, one configuration, under 0.6M learned parameters per robot:**
   - CausalWorld (TriFinger): against the nine published agents, trained with dense rewards for 10M–100M steps;
   - Meta-World (Sawyer): Meta-World+ and the baselines' own protocols;
   - OGBench (UR5e): learning from its play datasets.
   ManiSkill3 (no published numbers) and MIKASA-Robo (needs vision) are out. Locomotion suites go to NeurIPS.
3. **Six results:**
   - H1: CausalWorld, transfer across physics.
   - **H2, the headline:** ML45's never-seen tasks ≥ 60% after 10 tries. The best published is about 40%, after
     50M–400M steps of meta-training.
   - H3: Meta-World's 50 tasks ≥ 67.6% with ≤ 25k steps a task (TD-MPC2's level at 100k), and SEAR's 20 hardest ≥ 0.62.
   - H4: OGBench, three cubes ≥ 30% and four ≥ 10%, where offline goal-conditioned RL scores 0–4%.
   - H5: understanding, against same-size models trained on the same data.
   - H6: self-knowledge, and emotion's gain (E1-MU3, E5).
4. **The mechanism:** every part lesioned at equal compute, each losing only its own ability.
5. **The rules:**
   - every environment step counted;
   - published baselines at matched budgets, in their own protocols;
   - IQM with bootstrap intervals, over 5, 10 or 8 seeds (CausalWorld, Meta-World, OGBench);
   - a lockbox;
   - anonymized code.
6. **The schedule:** gates G1 (Nov 9, CausalWorld), G2 (Dec 7, MT10), G3 (Dec 14, ML45 ≥ 40% and the 50 tasks) and
   G4 (Dec 21, OGBench). Abstract Jan 21, paper Jan 26, 2027, to be confirmed when ICML 2027 announces its dates.

**Consequences:**
- About 78 box-hours ($80–120) to the submission.
- Meta-World is the critical path for tier A. If it misses G2, CausalWorld and OGBench still make a two-robot tier-B
  paper, and Meta-World moves to NeurIPS.

## ADR-E59 — MU thinks with feeling: gut feelings and isomorphic thinking, by thought experiments (2026-10-20)

**Dawit:** *"robots that think will be a good future, not internet-sized models that are good world models ... two
things I want to extremely highlight: emotions (as well as gut feeling) and isomorphic thinking ... extremely, geniusly
innovative."*

**Context:**
- The code review of 2026-10-20 found three things:
  - MU-3 never writes its own experience to memory;
  - its analogy copies a grip, not a reason;
  - its relations are ours.
- Modern world models are brittle, model appearance or task value rather than causes, and adapt only by retraining
  (Physics-IQ; IntPhys 2; V-JEPA 2 re-runs).
- MU v4's emotion, as built, is a recurrent state valuing a few meta-actions: close to World Models' M→C plus
  homeostatic RL, and worth about +0.05.

**Decision** (design: `Step 1/math/19_thinking_with_feeling.md`):
1. **Thought experiments, in Craik's small model of reality.** MU finds a scene's causal structure (free, constrained,
   supports, tool, blocked, liftable, reachable) by imagined interventions in its learned object and hand models.
   None of these relations is designed.
2. **Isomorphic thinking.** Memory holds felt causal stories with roles and emotional arcs, written for life. A new
   scene is mapped onto them by structure (systematicity, slippage), and the mapping gives both the plan and what to
   expect. Two compared successes give a schema. At an impasse, the scene is re-described: the MU jump.
3. **The gut.** A felt-similarity space, grounded in the body, gives each option an instant felt value from past
   instances. It carries the somatic markers, the predicaments, and the goal felt from reward.
4. **Emotion governs thought.** It chooses fast or slow, how loosely to map, when to persist, re-describe or ask, and
   how strongly to write (relief tagging).
5. **The two minds teach each other.** Slow thinking's outcomes become gut instances, and its mappings pull situations
   together in the felt space. So intuition grows from reasoning and shifts from appearance to structure (F2).
6. **The predictions** (F1–F7, math/19 §5), each with its lesion and its falsifier:
   - automatization;
   - the relational shift;
   - the gut before knowledge;
   - predicament transfer;
   - insight;
   - ML45 ≥ 60%;
   - CausalWorld within 10 points of P0 across space B.

**Consequences:** this becomes the ICML paper's core (ADR-E58: H2 and H5–H6 test it). It is built in the order of
math/19 §7, on the toy world first, inside the existing gates.

## ADR-E60 — The parent in the new MU, and physics games as stretch benchmarks (2026-10-20)

**Dawit:** *"did we include the parent-child relation too? that is also extremely important in intelligence ... and
should we include games or not?"* Then: *"go ahead, those games look good too."*

**Decision:**
1. **The parent joins both minds** (math/19 §2.8):
   - demonstrations are stories in another body, mapped "like me" by structure, even across robots;
   - social referencing writes the parent's feeling into the child's gut;
   - scaffolding and weaning;
   - generations that ratchet.
   Predictions F8–F11, with lesions. The parent teaches only on training tasks, never on test tasks.
2. **Games.**
   - Not Atari or ProcGen: they need perception and a non-physical world model, and do not test what MU claims.
   - Stretch for ICML (H7, decided at G3): the Virtual Tools game (human data: 81% in 4.5 attempts) and PHYRE's
     cross-template transfer.
   - For NeurIPS: Crafter, for emotion and the gut with a body in a game.

## ADR-E61 — The whole mind on the Sawyer: play, stories, the gut and felt events, with oracle thought experiments (2026-10-20)

**Dawit:** *"ok go ahead"*, to connecting the whole mind on real Meta-World tasks, with a copy of the simulator in place
of the learned models for the thought experiments, on MT10 and on never-played tasks, before spending box money. Then:
*"make sure you have figure gifs as well."*

**Decision** (`mw_mind.py`; OBS 5.160):
1. **Play is reward-free and counted.**
   - It happens in one scene of each training task, a scene never tested.
   - Three verbs are tried in every way the structure allows, one way after another from where the last left the
     thing, so an end stop does not hide a way: press, carry, carry over.
   - Every play step counts as the robot's experience.
2. **Ways are in the body's terms:** toward the arm's root or away, to a side, up or down. So a story carries to any
   thing of its kind, wherever it stands.
3. **Recall.** Stories are scored by structure fit (mu_story) × how well they went × purpose (their way against the
   goal's). There is one candidate sentence per verb, and the gut's value is added, with bad weighing MARK times good.
4. **The gut's felt situation** is the thing's kind, the way, the verb, and whether this is the episode's first try. A
   stuck try on a task is written at MARK weight (frustration). Play is written at weight 1.
5. **Felt events end a try at once.**
   - dropped: a held thing is no longer felt;
   - stalled: the thing won't go;
   - bumped: coming to the thing made it worse.
   Then MU lets go, waits until things are still, re-ranks, and changes approach. After all approaches have failed
   once, it goes round again.
6. **The oracle is used only for the thought experiments** that give structure. No sentence is rehearsed in it: that
   would be planning with a perfect model. Rehearsal belongs to the learned models (the slow mind).
7. **Protocols.**
   - MT10 is one life through all ten tasks.
   - On ML10 test tasks, each task starts from the mind as play left it and learns only from its own episodes, as
     meta-RL's protocol has it.
8. **What a goal is about** is taken as the movable thing nearest the goal, until goals from feel.

**Consequences:**
- MT10 39/40 and the ML10 test tasks 18/20 (first episodes 4/5), with oracle thought experiments and visible goals.
  These are not comparable with published agents.
- The probe rules changed for the Sawyer, and the shared rule changed in mu_probe too:
  - constrained when its motions lie along one axis, however many pushes moved it;
  - each push counted once, by its first motion;
  - a do-nothing control.
  The toy checks are unchanged (8/8).
- New grammar verb carry_over; press comes from below for a rising way and follows the way the thing moves now. Felt
  events are dropped, stalled, bumped. check_grammar stays 6/6.
- Next: learned models in place of the oracle (box), goals from feel, ML45 in Meta-World+'s protocol.

## ADR-E62 — MU imagines the end and plays with goals of its own; development on a fixed split of ML45's training tasks (2026-10-20)

**Dawit:** *"make it the best as possible, and make it extremely innovative but super intelligent."*

**Decision:**
1. **Thought experiments about the goal, not only the thing.**
   - A free thing is imagined at other places, still, and MU feels what it would cut into: lowered at the goal, carried
     straight, carried over.
   - The relations are the goal's situation (in the air, inside, raised, sunken, level) and whether each way is
     blocked.
   - This is prospection: imagining the end state before acting (Schacter & Addis 2007), in the same small model of
     reality.
2. **Autotelic play.** Play sets its own goals where imagination says things could rest, or in the air, and remembers
   which verb reached them, with no reward (intrinsically motivated goal exploration: Forestier & Oudeyer 2017; Colas
   et al. 2022).
3. **Impasse:** when no story maps, rank every verb by its record in play and by the gut.
4. **Protocol.**
   - ML45's test tasks are reserved for the final evaluation.
   - Development measures on a split drawn by seed before any of it was looked at: ten of ML45's training tasks, never
     played.
   - Every change is compared with the previous mind on the same split, with the controls of OBS 5.161.

**Consequences:** a small gain (OBS 5.162). The next lever is composition at an impasse (tool use by re-description),
since choosing among the verbs is near its ceiling.

## ADR-E63 — Goals from feel: a hidden goal is a hidden cause, found by comparing moments that differ in one thing only (2026-10-20)

**Context:** the ML benchmarks hide the goal, and the plan's headline is ML45 (H2). MU must find the goal, and what it
is about, from the reward, within the meta-test protocol's ten adaptation episodes.

**Decision** (`mw_feel.py`, `MWMind.live`; OBS 5.163):
1. **Evidence.** All-else-equal comparisons of remembered moments (the thing moved, held the same way, nothing else
   moved) vote over a 2.5 cm grid of places. Only which moment felt better counts, so the reward's scale and its other
   terms (grip, the hand coming to the thing) do not mislead it.
2. **What the goal is about.** Comparisons where only the hand moved say whether the reward wants the hand at a thing
   (the goal is that thing's) or somewhere else (the hand's own).
3. **Acting.** Explore the ways the structure allows until enough is felt, then re-aim at the belief every 20 steps;
   feel around it in adaptation; go to it in evaluation. The approach (verb) is chosen as with a visible goal: stories,
   the goal's imagined situation, the gut.
4. **Protocol fidelity.** The task is held across resets (`MWPool.hold_task`), as Meta-World's own meta-test does.

**Alternatives tried and dropped:**
- Consecutive moments only. These were fragile: a change of grip or a lift bonus between them corrupts the vote.
- The place of the highest reward. The reward is flat over the goal's whole radius, so the first point that reached it
  is up to 5 cm off.

## ADR-E64 — MU's own learned models on the Sawyer: reuse CausalWorld's, poke in imagination, and touch to find out what imagination cannot know (2026-10-21)

**Dawit:** *"anything else to fix before box?"*

**Context.** Every result on the Sawyer so far had MU's thought experiments answered by the simulator (OBS 5.160–5.166).
The box run must replace that with MU's own learned models. Three facts shaped the decision:
1. **The CausalWorld models fit unchanged.** They are object-centric (`cw_objworld.ObjectWorld`, `HandWorld`), and MU's
   view of the Sawyer was built in their format (mw_objects: objects as 16 numbers, three fingertip points).
2. **Long imagined rollouts diverge.** In a rehearsal, imagining the grammar's whole approach (160 steps) compounded
   the model's errors until predictions exploded. Nothing touches the thing until the end anyway.
3. **A learned model cannot see a hidden joint.** It knows a thing by its felt shape, place and motion. A drawer's
   handle and a puck can look alike, so in a scene never seen it cannot know the handle slides only one way until
   something pushes it.

**Decision:**
1. **Record:** `mw_record` writes every step MU takes in the world model's format (mov, fix, tips, cmd, mov2, tips2):
   play, practice, and its experiments. The hand's command is the action times 1 cm. The pads also close or open along
   the line between them.
2. **Imagine short and local:** `mw_imagine.probe_learned`. The probes are pokes with the hand imagined in place, as in
   CausalWorld (mu_probe):
   - the closed hand just behind the thing, pushed 15 steps, eight ways and down;
   - or the pads around it, squeezed and lifted.
   The same rules read the outcome as with the simulator. A member predicting a thing moving more than 5 cm in a step
   is not believed.
3. **Sure or try for real:** every member imagines every poke. If they agree on what the thing is, MU trusts
   imagination; if not, it experiments in the scene itself (counted steps). Infants learn hidden joints this way, by
   touching.
4. **The scene's solids by touch** (`mw_felt`, prototype): lowering the open hand at places gives a felt height map.
   A wall in the way is found from it. A goal inside a cabinet is not (a height map felt from above has no overhangs),
   so the first box run keeps the simulator's geometry for imagining the end (`MU_END=sim`) and measures with it off.
5. **The box queue** (`run_queue_mw_learn.sh`, `launch_mw_learn.sh`, `watch_mw.sh`):
   - collect play and practice in the 35 dev-train scenes;
   - train both models;
   - measure prediction in never-played scenes;
   - measure imagined structure against the simulator's;
   - run the hidden-goal development split, seeing through the learned models and, from the same mind, through the
     simulator.
   At most four heavy processes; one W&B stream; pull at every stage. Rehearsed end to end on the Mac in 28 s with
   tiny settings (`collect_mw.py`, `eval_mw_learned.py`).

**Risk measured first:** the ensemble's agreement must mean something. In the rehearsal, a model trained 50 steps was
"sure" and wrong. The box run reports how often "sure" is right; if it is overconfident, novelty (unlike any thing played
with) must also send MU to try for real.

## ADR-E65 — Experiments are paid for and remembered; an ensemble whose members know different tasks; ML45's test held for the end (2026-10-21)

**Context:** OBS 5.168.
- MU re-ran its real experiments in every episode of a held task, and their steps were not charged to the episode's
  budget.
- The ensemble's agreement was right 81% of the time; in two never-played scenes it agreed and was wrong.

**Decision:**
1. **Remember what was found.** `MWMind.see` keys each scene by its task and its things' starting places. Once its
   structure is found (by imagination or by experiment), it is reused, not re-tested.
2. **Pay for real experiments.** Their steps become a debt paid from the next episodes' budgets before MU acts. In the
   protocol's ten adaptation episodes, an unsure scene costs about two to four of them (faucet-open 1,159 steps, hammer
   2,126).
3. **Task-level bootstrap** (`train_objworld_mw.py`). Each world-model member learns from its own random 75% of the
   tasks. Their disagreement then says "this is new to me" (Lakshminarayanan et al. 2017; Pathak et al. 2019).
4. **The next box queue** (`run_queue_mw_v2.sh`, `launch_mw_v2.sh`, `watch_mw_v2.sh`):
   - all 45 training tasks collected in 9 parallel groups, at most four at once;
   - minds merged without and with the dev tasks (`merge_minds_mw.py`);
   - a dev pair and an all-45 pair of models;
   - calibration, then the development split.
   ML45's five test tasks run only with `FINAL=1`. The queue was rehearsed twice on the Mac with tiny settings. The
   first rehearsal caught a bug that would have wasted a box run: bash's built-in `GROUPS` variable silently ignores
   assignment. The final stage was rehearsed on push-v3, never on a test task.
5. **ML45's test is run once, at the end:** after the changes that make MU genuinely smarter (learned motor schemas,
   rehearsal in the learned model), so that no later change is tuned on it.

## ADR-E66 — Hot and cold, warmest first; manners belong to things and stay off; decisions on ten goals per task (2026-10-21)

**Context:** OBS 5.170.
- Assembly had never succeeded. Its reward comes in stages, and MU's goals-from-feel was outvoted by the many
  comparisons it makes near the start (grasping, lifting).
- A press's side, learned by trial and error, helped where it was aimed and cost the development split twice.
- The development split at four goals per task was too noisy to decide on: the same mind scored 81/120 on the four
  goals used during development and 58/120 on four new ones.

**Decision:**
1. **Warmest first** (`mw_feel`, on). A comparison counts exp(6 (r / best − 1)); older ones fade at each new best. On
   the ten never-played tasks at ten goals each: 172/300 → 204/300 (paired difference +0.107, 95% CI
   [+0.037, +0.177]).
2. **A press's side is the thing's own, and off** (`MU_SIDES=0`). The trial-and-error search is kept as code,
   remembered per thing in its scene, never in the gut. It cannot work while MU cannot tell, in an adaptation episode,
   that it succeeded.
3. **Off, recorded:** a stall near the believed goal as arrival (`MU_FELT_STALL`), felt success as success
   (`valence="success"`), turned the same way in all else equal (`MU_FEEL_TURN`), votes balanced by region
   (`MU_FEEL_CELLS`), two readings tested (`MU_FEEL_TWO`).
4. **Decisions use the protocol's ten goals per task** (300 evaluation episodes, a paired bootstrap over the 100
   goals), run by `scripts/dev_eval_mw.py`, one meta-test per worker. Goals 0–3 were looked at during development;
   goals 4–9 are reported apart as fresh.

## ADR-E67 — A near-miss search in evaluation, carried across its episodes; exploration changes stay off (2026-10-21)

**Context:** OBS 5.171. The failures left are wrong beliefs (pick-place-wall, stick-push), no belief (button-press-wall),
and beliefs a few centimetres off (assembly, handle-pull-side). In evaluation, when MU's verb was done where it
believed the goal was and nothing happened, it gave up the approach; the three evaluation episodes of a goal then
failed alike.

**Decision:**
1. **Near-miss search** (`MU_EVAL_SEARCH`, on): when a verb is done at the believed goal and the episode has not ended,
   try the same approach a little off (along the path for a thing on one, else each way, 3 then 6 cm). Triggered by
   the verb's own felt event (done), not by the thing standing still, which pulled slow presses away.
2. **Carried across the evaluation episodes** (`MU_SEARCH_KEEP`, on): after a failure, the search goes on; after a
   success, the next episode starts as the successful one did. The only feedback used is the episode ending at
   success, which any agent with memory sees. 205 → 212 of 300 (paired 95% CI [+0.003, +0.047]).
3. **Off, recorded:** feeling around that moves on when the thing is still (`MU_AROUND_FIX`, alone or only while the
   task has not felt like success, `MU_SATISFY`), going further the warmest way (`MU_PATTERN`), recent partners in the
   feel (`MU_FEEL_RECENT`), down-first and holding in the search (`MU_SEARCH_DOWN`, `MU_SEARCH_HOLD`), believing the
   place or repeating the try that felt like success (`MU_REMEMBER`).

## ADR-E68 — No simulator at test time: learned models, touch, and experiments in the benchmark's own steps (2026-10-21)

**Context:** OBS 5.172. At test time MU still used the simulator three ways: thought experiments in a saved copy,
the goal's situation from its geometry (worth about 0.1), and real experiments that restored it afterwards.

**Decision:**
1. **Seeing** (MU's learned models, box run 5.168): imagined structure, as good as the simulator's (219 vs 212).
2. **Imagining the end against what MU has felt** (`MU_END=felt`, default; `mw_felt`): touch at the believed goal,
   four places around it and four on the way, paid from an adaptation episode's own steps; only things MU found free
   are imagined elsewhere. With the goal shown (one counted episode), at most 120 steps of touch.
3. **Real experiments in the benchmark's steps** (`MU_REAL_EXPERIMENT=honest`, `MU_TARGETED=all`, defaults;
   `mw_probe.ProbeReal`): a lift, then five short pushes, each group from the clean start of an episode; nothing
   saved or restored.
4. **Kept off, measured:** re-grasp on a slip (`MU_REGRASP`, neutral alone, rescues the frozen-search fix) and feeling
   around that moves on when the verb is done (`MU_AROUND_DONE`, neutral).
5. MU's memory keys no longer hold the task's name.
6. The honest number for the development split is 0.65–0.68 (196 and 205 of 300). ML45's test tasks, run once with
   learned models for all 45 training tasks, give the comparable number.

## ADR-E69 — ML45's test tasks run by the honest pipeline; a second run only through a pre-set gate on the development split (2026-10-21)

**Context:** OBS 5.173. The first run of ML45's five test tasks (honest pipeline, models trained that day) gave 0.500.
The same day's models read structure far worse than the first box run's (11% vs 50%) and the development split fell
to 0.46.

**Decision:**
1. **The first run stands** as the pre-registered result: 0.500 (75/150).
2. **A second run only through a gate fixed in advance on the development split** (0.55), never on test results.
   Two fixes of the data and the training failed it (0.477, 0.447); the first box run's models passed it (0.550), and
   the second run gave 0.520 (78/150). Both runs are reported, side by side.
3. **The emotion lesion** (`MU_LESION=gut`) is part of every final run: so far −0.013 and −0.040, neither significant.
4. **Box runs make everything on the box** when the link is slow (`run_queue_mw_v3*.sh`); only results, minds and
   models come back; files over a few hundred KB go up in 100 KB pieces with checksums.

## ADR-E70 — Insight: a success is explained by experiment, and only a cause that replicated is acted on (2026-10-22)

**Context:** OBS 5.175–5.176. MU felt success in adaptation more often than it reproduced it in evaluation. Acting on
the place where success was felt traded tasks (OBS 5.171).

**Decision:**
1. **Insight is on** (`MU_INSIGHT=1`, `mw_insight.py`). It was developed on goals 0–9, frozen, and passed on goals
   10–19 in the same direction. Pooled over 200 goals: +0.038 [+0.010, +0.070].
2. **The rules of the experiments are part of the method, not parameters:**
   - a test counts only from a clean episode (no structure experiments first, at least 400 steps to act);
   - a refutation needs the cause to have been brought about;
   - a cause must replicate, or it is doubted again;
   - the aim and the verb that worked are kept as they were.
3. **Recent partners in the feel stay on** (the code's default): the honest pipeline measured them (191 vs 183). The
   off verdict in ADR-E67 was measured with the simulator.
4. **Next:**
   - measure insight's emotional components by lesion: doubt after a failure to replicate (disappointment), and the
     felt success that starts it;
   - insight during practice, and a parent who shares what its insight found;
   - tool use, for the successes MU felt but could not explain (stick-push).
   - Any further ML45 test run goes only through a gate fixed in advance on the development split (ADR-E69).

## ADR-E71 — MU sees: a depth view replaces the simulator's imagination at test time; results with the old leak are relabelled (2026-10-22)

**Context:** OBS 5.181. Exploration of free things used imagined resting places, from lowering the thing in a copy of
the simulator, at test time.

**Decision:**
1. **`MU_PLACES=seen` is the default.** At test time MU's only view of the scene's shape is a depth view from above,
   taken before acting, with its own arm left out and its things' footprints kept. The simulator is used only in
   play (training time).
2. **Earlier results are relabelled**, not deleted. The development split numbers of OBS 5.172–5.180 carry
   "simulator help in exploration". ML45 run 3 is reported as rerun honestly: 0.633, the same total.
3. **Decisions use seeds.** MU's exploration is chaotic. A change is kept when it wins over several exploration seeds
   or lives, not on one configuration's ±10/300.
4. Learned goal places from the parent's pointing are off (no transfer of a place's look).

## ADR-E72 — The MU jump is measured on five lives per arm; one box run settles the battery (2026-10-22)

**Context:** OBS 5.181–5.183. MU's exploration is chaotic; one configuration's ±10/300 is noise. The jump looked
positive on one configuration (+0.050 [−0.017, +0.120]).

**Decision:**
1. **Every claim from now on rests on five lives per arm** (own play and practice), pooled goal by goal
   (`scripts/seeds_gate_mw.py`). Life-level differences are reported too.
2. **The jump practises with the agent:** its felt memory of jumps is learned in training tasks only, kept for life,
   and lesioned separately.
3. **ML45's test runs only through the gate** in OBS 5.183, on the kept configuration's five lives.
4. Box: `launch_mw_seeds.sh` + `watch_mw_seeds.sh`. CPU only: about 120 core-hours, about 1¾ h on 128 cores, ≥128 GB.

## ADR-E73 — Nothing from the simulator in training; motor skills learned in play; each life sees through its own models (2026-10-22)

**Context:** OBS 5.184 and 5.188, and three objections a reviewer would raise. First, play ran its experiments in a
copy of the simulator: saving and restoring the physics, and lowering things at places to find surfaces. Second, the
verbs' motor parameters were designed. Third, the model pair used everywhere was chosen by a development gate (about
0.025 above a fresh seed). Also, the gut and analogy ranked three or four verbs that MU tries anyway, so they could not
matter.

**Decision:**
1. **Honest play** (`MU_HONEST=1`, `mw_mind.play_honest`). MU looks (the depth view, mw_see), pokes each thing each
   way and tries to lift it, and tries its verbs toward places it sees. Every try starts from the benchmark's reset
   and every step is counted. Without models, practice's experiments are real too (`mw_probe.ProbeReal`).
2. **Learned motor skills** (`MU_MOTOR=learned`, `mw_motor`). The grammar of contact events stays innate: reach,
   close on what both pads touch, carry what is held, let go. How each verb is done is learned in play, by babbling
   and refining, and felt into a motor gut:
   - where a grasp closes and how high the hand comes over;
   - which side a press comes from, how far off it starts and how high it pushes;
   - how high a thing is carried over.
   In a task the gut chooses the way among the remembered ones and new ones, and a way that failed here is marked.
   The gut and analogy now choose in a space too large to try exhaustively.
3. **Each life sees through models trained on its own recorded experience** (model seed = life). No pair is chosen.
4. **Gates (OBS 5.190):** non-inferiority at −0.03, pooled over five lives. First honest play against the old
   pipeline, then learned motor skills against the designed verbs. ML45 runs only if both pass.
5. Box: `launch_mw_learned.sh` + `watch_mw_learned.sh`. CPU for lives and tests, the GPU for each life's models.


## ADR-E74 — Doing again what felt best: MU repeats its best adaptation episode first; every test measured both ways (2026-10-26)

**Context:** OBS 5.213. The whole MU meets Meta-World's success in adaptation in 85% of development goals (68–75% of
ML45's test goals), but keeps it in evaluation far less often. In evaluation it acts on what it believes, and in most
such goals the success was not understood (insight confirmed no cause) or not felt at all (the reward stayed below what
success felt like in practice). Meta-World is exact: the same motions from the same start bring the same moments back.

**Decision:**
1. **The circular reaction** (`MU_REPEAT=1`, `mw_repeat`): MU keeps every motion of every adaptation episode and the
   reward it felt. In evaluation it first does again the episode whose best moment felt best (no threshold), the hand
   pulled back to its old path if it strays. If that episode ends without success, MU acts as before (belief,
   insight, the near-miss search); a repeat that worked is repeated.
2. **Both ways from one adaptation** (`MU_EVAL_BOTH=1`): every test copies the mind after adaptation and evaluates
   with the repeat and without it. The repeat's effect is then paired goal by goal with no variance from adaptation,
   and every earlier comparison (each part removed, generations) is reported both ways.
3. **Kept only through gate R** (OBS 5.213): PJR above PJR_own over ten lives, CI above zero. ML45's headline is
   declared before the run: PJ45R if gate R holds, else PJ45R_own.
4. **Reported as what it is:** a motor memory that relies on each episode of a goal starting the same way, not
   understanding. Any method could repeat its best adaptation episode, so baselines' share of goals that met success in
   adaptation is to be reported beside MU's.
5. Box: `launch_mw_box4.sh` + `watch_mw_box4.sh` (`run_queue_mw_box4.sh`), traces first (`trace_mw_goals.py`).

## ADR-E75 — Three proofs before the paper: a fair comparison, a second benchmark, isomorphic thinking or an honest claim without it (2026-10-27)

**Context:** OBS 5.213–5.216.
- MU reaches 0.749 on ML45's test tasks with the repeat.
- Any method could repeat its best adaptation episode.
- Meta-World's own evaluation overstates per-goal success (OBS 5.215).
- The CausalWorld numbers come from a sibling mind without the gut, the parent, the repeat or learned grips. Its play
  saw held-out (space B) physics, and its test worlds were also its development worlds.
- Isomorphic thinking has not paid, and relational analogy never acted in the whole MU (OBS 5.216).

**Decision** (each criterion fixed before its run):
1. **The fair comparison** (OBS 5.215): RL² and MAML-TRPO re-trained with their own code, three seeds, per goal and
   with MU's repeat. Proven if MU is above each with the repeat (CI above zero), and MU meets success in adaptation
   more often.
2. **A second benchmark:**
   - (a) ML10 with the same mind (OBS 5.216): a replication, not a second benchmark.
   - (b) CausalWorld with the ideas that pay on Meta-World, built into its mind: the gut, the teaching parent, learned
     grips (the designed clip kept as the comparison). Five seeds, each its own play in space A only, its own models
     and life. Tests on every protocol; the headline on lockbox worlds never used in development.
   - Proven if removing the gut and removing the parent each cost at least 0.02 (paired CI above zero, at least 4 of 5
     seeds), and pushing stays at least at the published oracle with its CI above the best single agent.
3. **Isomorphic thinking:** first story recall's structure mapping lesioned in the whole MU with the repeat (PJR_noan,
   ten lives). Then schema experiments (`MU_SCHEMA`):
   - two successes from different tasks that share a relational skeleton become a schema;
   - when stuck, MU tests the places a schema binds in the new scene, quarantined from its votes;
   - the repeat keeps what works.
   - Gate S: PJS above PJR (CI above zero), and above the schema bound to a random structure.
   - If neither pays, the paper says so: isomorphic thinking was built and measured, and bought nothing on Meta-World.
4. **One box run for 1, 2a and the rest of box4** (ablations, generations, PJR_noan): a GPU and at least 128 CPUs.
   CausalWorld follows once its code is built and rehearsed.

## ADR-E76 — CausalWorld's fine control is learned, as grips now are; designed rules only where they mirror innate control (2026-10-28)

**Context:** OBS 5.223–5.238.
- Proof 2 fails on its headline: the designed clip reaches 0.697 on pushing's lockbox, learned grips 0.528, against
  the published 0.804 (OBS 5.232, 5.233).
- The grip learner was fixed by letting the motor gut learn what each part of a grip does (`MU_GRIP_PARTS=2`: pushing
  0.437 → 0.583 on the development worlds; with it the gut buys +0.163 in 5 of 5 lives). More practice, refining whole
  grips and more play rounds did not help (OBS 5.227–5.229).
- Designed fine-control rules did not help: turning the block to the goal's yaw (−0.099, then −0.010; the fingers
  cannot turn a held cube, and squaring a block loses the axis-aligned overlap's margin), placing within 4 mm (+0.013,
  CI touching zero).

**Decision:**
1. What pushing still lacks (sliding a held block the last millimetres, turning it in the hand) is to be learned in
   play, with felt values over the parts of the movement, as grips now are, not designed.
2. A designed rule is tried only where it is the body's innate control (the lift's VIGOR: effort grows while a block
   will not rise). `MU_NUDGE` (the push grows while a block will not slide) is that rule for the last millimetres
   (OBS 5.238), and the last designed rule tried.
3. Every CausalWorld change keeps the pre-registration: development worlds first, the lockbox only for a declared
   headline, on worlds never touched (`CW_LOCK_FROM`).
4. Meta-World's one weak task, box-close (0.05; 0.25 with schemas), is diagnosed from traces before any change: MU's
   belief of the lid's goal is 35 cm off, and its "onto" jump seldom finds the box.

## ADR-E77 — The body's grip-force control is innate and adopted: grip harder when a held block slips or sinks, hold it lighter when it will not come (2026-10-30)

**Context:** OBS 5.243–5.247.
- Picking's blocks reached their goal and were lost: sinking in the grip, or let go while held at the goal. The grip
  reflexes (`MU_GRIP_REFLEX`: holding a goal in the air is the task; a sinking block is squeezed harder at once) paid
  +0.044 on picking's development worlds and +0.029 on a fresh lockbox (OBS 5.244).
- The rich step log showed most carries failing for another reason: squeezed hard, the position-controlled fingers
  spent their torque squeezing and could not move the block (P0: final success 0.92 below a 1.8 cm squeeze, 0.23
  above). Nothing ever lowered a squeeze chosen with the grip.
- Loosening to move (`MU_GRIP_EASE`: while a borne block will not come, the squeeze eases, and the reflexes raise it
  again if it slips or sinks) paid on both tasks, with the designed clip and with grips MU learned itself, in 5 of 5
  lives each (OBS 5.246, 5.247). On a fresh lockbox (worlds 200–249): pushing **0.803 [0.793, 0.812]**, above SAC
  (0.723) and level with the best of nine per protocol (0.804); picking 0.503 (PPO 0.614).

**Decision:**
1. **MU's CausalWorld body** is `MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25`, one configuration for every
   task. Its declared headline is OBS 5.246's (lockbox 200–249).
2. **ADR-E76's point 2 is revised, not dropped.** "`MU_NUDGE` is the last designed rule tried" was premature. The grip
   reflexes and the easing are added under its own principle: they are the body's innate control. Grip force rises
   within ~70 ms of a slip and is kept a small margin above the slip limit (Johansson & Westling 1984). What MU must
   learn (grips, how to move a thing) stays learned.
3. **Proof 2** is met on pushing by the designed clip with that body. With grips MU learns itself the development worlds
   reach 0.730 (OBS 5.247); their own declared lockbox (fresh worlds 250–299) is next, as is picking's heavy-block gap
   (P2: 0.18 against 0.66).

## ADR-E78 — The paper's numbers come from one final declared run; every earlier headline is reported beside it (2026-10-30)

**Context:** CausalWorld has had three declared headlines on three fresh lockboxes (OBS 5.242 on worlds 100–149, 5.244 on
150–199, 5.246 on 200–249), each declared before its run and each on worlds never touched. Each is fair on its own, but
reporting only the best of several would select on the lockbox.

**Decision:**
1. When development stops, **one final declared run** measures MU's single final configuration on worlds never used
   (CausalWorld from world 300 on; Meta-World's ML45 test tasks with goals never drawn), all five lives, every task of
   the benchmark set (ADR-E58). The paper's headline numbers are that run's, whatever they are.
2. **Every earlier declared headline is reported beside it** (`docs/OBS.md`), with its configuration, so a reader sees
   the path, not only its end.
3. The comparison stays as it is: the published agents' own numbers under CausalWorld's own protocols, episode
   lengths and metric (OBS 5.120's time rule); the meta-RL baselines re-run with their official code and every goal
   counted the same way as MU's (OBS 5.215); paired intervals over lives; IQM beside the mean (ADR-E58).
4. Claims say what is designed and what is learned: the designed clip's headline and the learned grips' are reported
   separately (ADR-E77).

## ADR-E79 — The Sawyer looks higher for a hold only once holding low has failed (2026-10-31)

**Context:** OBS 5.240, 5.245, 5.248, 5.251. Box-close's lid can only be held by its handle, 8.2 cm above where the lid
is seen; a grasp range up to 10 cm for every thing lifted box-close (0.21 → 0.55) but cost the development split −0.016;
bounding it by each thing's seen top kept the gain but cost the same, all of it on things seen tall but held well low.
Counting, from its own felt grasps, how a thing's holds have gone in the task, and looking higher only once fewer than
half of 3 or more held, keeps the development split (−0.003, gate GA) and lifts ML45 to 0.847 (+0.033 over the same
minds without it, CI above zero).

**Decision:** MU's Sawyer configuration adds `MU_GRASP_SEEN=1 MU_GRASP_SEEN_AFTER=3` (with `MU_MOTOR_PARTS=1`, OBS 5.241).
Frustration widens the search: a hand looks for another hold only when the first ones fail. Handle-pull-side's −0.077
stays open (its handle is seen tall and its low holds fail; how to pull it is the next question there). The paper's
ML45 number is the final declared run's (ADR-E78).

## ADR-E80 — A grip's squeeze is chosen by feel: no floor from other tasks, the gentler of grips imagined alike, the lightest that held (2026-10-31)

**Context:** OBS 5.250–5.257. Lives differ on picking (0.65–0.66 against 0.36–0.46 on the lockbox) because the weak
lives squeeze too hard from their first plan, and squeezed hard, carries stall (OBS 5.246). It is not the world model
(the swap, +0.03) and not coping (it never fires). The squeeze is pinned twice: a floor the stories lend (a ratchet over
the life: a story keeps the hardest squeeze its episode reached after slips and lends it to the next), and imagination's
choice among recalled lifts that were valued by lifting only (play never carried; imagination sees the lift, not the
carry). Removing either alone changed nothing; removing both (OBS 5.257) lifted picking +0.028 (4 of 5 lives).

**Decision:** MU's CausalWorld body (ADR-E77) adds `MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1`. What a block needs is
felt on that block (slips and sinking raise the squeeze; a squeeze that held and moved it is remembered), not lent from
other tasks; of ways imagined alike, the one with less effort is taken. **Still open:** the weak lives remain weaker
(life 2 hardly moved): their recalled lifts squeeze hard and imagination still prefers them. The cure is in what a grip
is valued by: how it carried, not only how it lifted (play that carries, or imagination that sees the carry).

**ADR-E80, addendum (2026-10-31, OBS 5.258):** imagination runs 150 steps (`--H 150`), through the lift and the carry,
so a grip is judged by how the block is carried, not only how it is lifted: picking +0.027 (the weak lives most), pushing
+0.010. Life 0 lost (−0.100); how far imagination should run, and why the strongest life lost, is the next question.

## ADR-E81 — MU practises what it fails at, in its own memory, as IDEA.md's mind would (2026-10-31; ADOPTED 2026-11-02 after OBS 5.265)

**Context:** OBS 5.250–5.264. MU's remaining losses on CausalWorld are motor skills it never practised: heavier blocks
never brought to their goal, blocks placed but left turned. Its memory of grips holds only play's lifts, valued by how
they lifted (play never carried), and stays frozen after play; a failure makes MU think again but never teaches it.
Its world model's members share a blind spot (light grips under load) that no caution can see; only new experience can
fill it. "If it is intelligent it should be able to do everything" (Dawit, 2026-10-31): not know everything, but learn
what it cannot yet do.

**Decision, in IDEA.md's terms:**
1. **Felt memory, written once** (IDEA.md: "felt memory ... re-learned at once"; ADR-E49's one-shot memory): after its
   life, MU practises, and every try becomes one felt episode in its memory of grips, valued by what it did: half how it
   lifted, half how far it carried its task. A grip is what it does to the body and the task, not only how high it rose.
2. **Emotion steers** (IDEA.md: "frustration as the temperature of thought (the MU jump when stuck)"): a world where the
   try fell short is tried again, the same block and goal; frustration raises the temperature of thought at each retry,
   so further analogies come up and grips are varied more. What is practised is what MU itself fails at; nothing names it.
3. **Arousal gates writing** (McGaugh 2004; IDEA.md's neuromodulation): a try that surprised imagination is written
   more strongly.
4. **No weight changes, no reward function, no policy gradient** (IDEA.md): the world and hand models, the stories and
   the gut stay the life's own; only felt memory grows. Practice happens in the life, in the training space only (P10
   within space A, seeds never a test's); tests stay frozen, the lockbox untouched.
5. **Next, by the same rule:** what fails beyond grips (an in-hand turn; the Sawyer's holds) is practised the same way,
   and two compared successes become a schema (IDEA.md's isomorphic thinking).

**Outcome (OBS 5.265, 2026-11-02, box F): adopted.** On the development worlds, paired by world on one machine:
- picking +0.080 [+0.056, +0.104], better in 5 of 5 lives;
- pushing +0.067 [+0.051, +0.085], better in 4 of 5.

That puts picking at 0.643 and pushing at 0.878. On fresh training-space worlds, practice raised picking's mastery
from 0.37 to 0.54 and left pushing's at 0.40, so nothing is mastered yet. Pushing's training-space misses are blocks
placed but turned, and memory of grips cannot fix those. The fingers turned a held block only part of the way
because the turn led them too gently (0.05 rad a step), not because of the hand's reach. A turn that leads them as a
carry does turns it 80–86% of the way (OBS 5.266's corrected addendum), and is under test (OBS 5.269).

Follow-ups:
- OBS 5.267: the learned-grip children gain on picking (+0.036, 5 of 5 lives) but lose on pushing (−0.038, gate
  PRL fails). This is reported beside the headline family, and its cause is still to be found.
- OBS 5.268: a second session adds nothing, so one session of 12 rounds is enough.

A body change tested beside it, the slow-slide reflex (OBS 5.266), failed and stays off.

## ADR-E82 — Every change to MU is checked on every benchmark before it is adopted (2026-11-02; proposed)

**Context:** Dawit (2026-11-02): "if we fix another part of our idea to improve the best without jeopardizing its
great and super intelligence, we should test the other benchmarks or tests too." Until now a change was judged on the
tasks it was meant for. Three times today that hid or nearly hid a cost elsewhere:
- Practice (ADR-E81) helps picking and pushing, but the learned-grip children lose on pushing (OBS 5.267), and the
  first pick-and-place worlds look worse with the practised memory (OBS 5.272, running).
- Pick-and-place and stacking2 were last measured on 2026-10-19 (OBS 5.155), so two weeks of changes were never checked
  on them.
- Meta-World's mind has a practice of its own (`mw_mind.practice`: one pass, no retries) that ADR-E81's idea has not
  reached.

**Decision:**
1. **The regression suite.** A change is adopted only after it is measured on:
   - CausalWorld's four tasks (pushing, picking, pick-and-place, stacking2), development worlds, five lives, paired by
     world on one machine, for the designed-clip children (P) and, where the change can reach them, the learned-grip
     children (PL);
   - Meta-World's ML45 development split (ten lives), if the change touches what both minds share (an IDEA.md
     principle ported to both, as practice would be);
   - the understanding battery, if the change touches the world model, memory or imagination.
2. **The rule.** The change's own gate as pre-registered, and no benchmark below −0.01 (paired). A cost anywhere is
   reported beside the gain, and the change is reworked or narrowed, not adopted with the cost hidden.
3. **Order, to save box time.** The cheap target tasks first (CausalWorld picking and pushing). The suite only for a
   change that passes there, and before the next declared measurement.
4. **The final declared run** (ADR-E78) measures every benchmark once, on fresh worlds and fresh goals, with the one
   configuration. Earlier declared runs are reported beside it.
5. **Ideas, not tasks.** A principle adopted in one mind (practise what fails) is ported to the other (Meta-World) and
   tested there before the paper says MU has it.

## ADR-E83 — Practise what fails in Meta-World's mind too (2026-11-02; proposed, to be tested under ADR-E82)

**Context:** ADR-E81's idea (practise what fails, until mastered) won on CausalWorld (OBS 5.270: +0.086 picking and
+0.048 pushing on never-seen worlds). Meta-World's mind practises differently (`mw_mind.practice`): one pass of ten
episodes on one goal for each training task, with no retries.
- Searching wider when practice fell short of felt success (`aspiration`) did not help (OBS 5.165).
- Retrying what failed was never tried.

ADR-E82 says an idea adopted in one mind is ported to the other and tested before the paper says MU has it.
**Decision (proposed):**
1. **What is retried:** after the practice pass, each training task whose best felt reward fell short of what success
   has felt like (`felt_success`, as now) is practised again on a fresh goal. Up to three times, while it still falls
   short.
2. **Frustration:** each retry raises frustration's temperature of thought, as in CausalWorld (0.25 a retry), and the
   gut's marks of failed approaches stand. So a retry tries another way, and the MU jump comes sooner.
3. **Memory:** every retried episode is written into memory and the gut once, as every practice episode is. Nothing
   else changes: no weights, no reward function. The parent answers calls as in practice.
4. **Fairness:** only ML45's training tasks, on goals never used in evaluation. Test tasks stay untouched.
5. **Test:**
   - ML45's development split, ten lives, against the same lives without retries, paired by goal. Gate: above it,
     CI above zero, in at least 6 of 10 lives.
   - Then ML45's test tasks only in the final declared run (ADR-E78), and CausalWorld unaffected (separate minds).

## ADR-E84 — A lift toward a goal in the air goes toward it (2026-11-02; ADOPTED after OBS 5.276)

**Context** (OBS 5.271, 5.273, 5.276): MU's lift was held open across. One finger outpushed the other, and every lift
drifted about 10 cm, so heavy blocks ran out of time. Lifting straight up won the heavy blocks (P2 +0.20) but held far
starts against the arms' pull (P11 −0.07).
**Decision:** while lifting toward a goal held in the air, which leaves nothing to clear, the gripping fingers guide
the block across toward the goal, at most STEP / 4 a step (a lowering's own step across). A lift toward a goal to be
set down is unchanged (`MU_LIFT_GUIDE=1`, part of the body from now on, beside ADR-E80's switches).
**Outcome:** picking +0.044 [+0.026, +0.062] on the development worlds, 5 of 5 lives (0.643 → 0.687). Heavy blocks
+0.20; nothing else changes by construction (ADR-E82).
**Still to do:** practice (ADR-E81) was done with the old lift. The practised memory is re-made with this body before
the final declared run (ADR-E78).

## ADR-E85 — Felt physics: MU feels what each object is like and acts on it (2026-11-02; proposed)

**Context.** Dawit (2026-11-02): "what could we improve to make this intelligent guy intelligent as a human in
manipulation and truly smart?" MU is strong at *what to do*: it plans, imagines, recalls, and generalizes to worlds it
never saw. It is weak at *how its hand does it*, where people are effortlessly good (OBS 5.271–5.278):
- **It cannot feel what an object is like.** Mass and friction are invisible to it, and its world model is blind to
  them and fixed at test, so it acts alike on 20 g and 100 g.
- **Its fingers go to positions; they do not regulate force.** The squeeze is a by-product of how far past a face it
  aims. MU often *starts* hard: pick-and-place at 2.1–2.3 cm, though no fixed squeeze above about 1.5 cm holds
  anything. Its reflexes can only make a hard grip harder.
- **Practice fills a scrapbook, not a skill.** Whole tries are recalled by block size. It does not learn which part of
  a grip mattered, nor when a memory applies (OBS 5.272, 5.275).
- **No in-hand dexterity:** turning and re-gripping (OBS 5.266, 5.269).

**The evidence that a better way exists in this body:**
- The weight is felt within ten lift steps (r = −0.98, OBS 5.278).
- A grip started light, with the reflexes adding squeeze as the block begins to slip, held up to 90 g every time. No
  fixed squeeze held a block above 60 g (OBS 5.278's second probe).
- A gentle lift held what a fast one dropped (OBS 5.271's third probe).

**Decision (proposed), in stages, each pre-registered and checked on every benchmark (ADR-E82):**
1. **Start light** (Johansson & Westling 1984: grip force is set from memory with a small margin, and slips correct
   it). A grip starts at the lightest squeeze MU's memory has carried a block like this with, and the slip and sink
   reflexes add what this block needs. OBS 5.279 first asks whether a task practising itself already teaches this.
2. **Feel the weight, then act on it.** The block's rise in the lift's first steps, felt against how such blocks rose
   before, sets the pace (gentle when heavy) and the reflexes' ceiling for this block. The weight is felt, not given.
3. **Felt physics in imagination.** A perceived property of the object (a small latent its world model conditions on,
   inferred online from the first moments of contact, as people perceive heaviness) lets imagination predict *this*
   block. No weights change at test. This needs the world models retrained with the latent from play, which is in the
   training space only.
4. **Practice that builds a skill.** The gut (MU's learned felt value over grips, which already sees the scene's
   structure) learns from every practised try, so what works generalizes across objects and transfers only where tasks
   are alike.
5. **In-hand skills learned in play:** turning and re-gripping, babbled and refined as grips are.

## ADR-E86 — MU learns what holding is by playing at it: grasping play for the world model (2026-11-02; proposed, OBS 5.281)

**Context** (OBS 5.280): MU's imagination cannot imagine lifting a block. Its world models learned from play's babble,
whose grasp reflex pinches with all three fingertips about a block's middle and rises a little. They predict a block
held by MU's own grips falling about 2.7 mm a step. In four lives of five, no grip is ever imagined to lift, so
imagination cannot tell a good grip from a bad one. Picking runs on memory and reflexes, not understanding. Stage 3 of
ADR-E85 (felt physics in imagination) needs a model that can imagine a lift at all.
**Decision (proposed):**
- In each life, after its play, MU's own body plays at grasping. It carries out random grips over the range the mind
  can choose, in play's worlds (space A only), for half as many steps as play.
- The life's world model is trained on play and grasping play together, with the life's recipe.
- The hand model, the body, memory and the test are unchanged. No weights change at test.
- Grasping play is not task-specific (MU-must-generalize): the same random grips in every task, with subgoals from the
  goals as in every life and test.
**Checks** (OBS 5.281):
- First, on life 0: does imagination now foresee which grips lift (gate IM)?
- Then, on all four CausalWorld tasks, five lives, paired against the same recipe without grasping play (gate WG,
  ADR-E82).
- If it is adopted, the practised memory is made again with the new imagination before the final declared run
  (ADR-E78), and Meta-World's world model gets the same treatment (ADR-E83).
**Outcome so far** (OBS 5.281–5.282):
- Grasping play teaches the world model MU's own grips: one step on them 26% → 86% in picking; with the hand
  trained on it too, imagined lifts are the size of the real ones.
- But gate IM fails (pick-and-place's criterion was degenerate), and imagination's choice among MU's own
  candidates stays at chance: a grip's outcome is chaotic (OBS 5.282).
- Not taken to the benchmarks now. The plays and models are kept for ADR-E85's felt physics; ADR-E87 follows.

## ADR-E87 — Choose a grip by how well its kind has worked, learned from every try (2026-11-02; gate passed 2026-11-03, OBS 5.284; adoption UNDER REVIEW, OBS 5.287)

**Context** (OBS 5.282):
- MU's choice among its own candidate grips is at chance, with any imagination, including the world model taught
  by grasping play (ADR-E86).
- A grip's outcome is chaotic: a 0.1% change of squeeze moves pick-and-place's success by ±0.13. So no model can
  choose between near-identical grips.
- But the kind of grip matters: choosing the recalled grip that worked on two copies of a world gains +0.04 to +0.11
  on held-out copies.
- The gut, MU's felt value of options, sees only a grip's height, squeeze, pace and the block's size, not its
  arrangement relative to the scene. Practice (ADR-E81) froze the gut and only added tries to memory.

**Decision (proposed):**
- The gut's felt space gains the grip's arrangement relative to the scene. Candidates:
  - the grip's axis against the direction to the goal;
  - which face each finger takes relative to the goal and to the obstacle;
  - where along the face;
  - the turn the goal asks for.
- The gut learns from every practised try what it achieved (the try's own fractional success), at full weight.
- MU ranks its candidates by that felt value with imagination, as the gut already enters the score.
- This is IDEA.md's felt value: what is learned is "this way of holding works here", by experience, as people
  know it.

**Gate** (pre-registered before any benchmark run): on the choice probe's held-out worlds, choosing by the learned
gut beats a random choice (paired CI above zero) in pick-and-place and in at least one other task, and is not worse
in any. Then every benchmark (ADR-E82).
**As built** (`step1/external/cw_judge.py`, `MU_JUDGE`):
- The felt space is the grip relative to the scene (`cw_judge.features`): the axis against the way to the goal, the
  third finger's side, the pair, the swing, the turn, the way, and height, squeeze, pace, place, valence.
- Deliberate practice fills it: each life tries its own 16 candidates in copies of 96 training worlds a task.
- The judge values a candidate by its 25 nearest tries; it chooses, and imagination breaks its ties.

**Outcome** (OBS 5.282, 5.284):
- In the probe it chose better than chance in every life: picking +0.073 and pick-and-place +0.092 a decision on
  average.
- On the benchmark, against PV2: pick-and-place +0.096 [+0.069, +0.123], picking +0.045 [+0.023, +0.067], pushing
  +0.021 [+0.008, +0.034], stacking2 +0.014 [−0.009, +0.036]. Gate JD passes.
- Against today's previous configuration: pick-and-place 0.253 → 0.451, picking 0.687 → 0.749; pushing and stacking2
  hold.

**The configuration from now on:**
- every task practises itself (OBS 5.279's memory);
- the felt judge chooses the grip (`MU_JUDGE`);
- ADR-E84's body;
- the original world and hand models.
- Grasping play's imagination adds nothing with the judge choosing (GJV2 − JDV2 ≈ 0, OBS 5.285), so it is not part
  of it.
- **Confirmed on fresh worlds** (OBS 5.286, worlds 10,000 i + 500…509): pick-and-place 0.235 → 0.430
  (+0.195 [+0.153, +0.235]) and picking 0.684 → 0.737 (+0.053 [+0.018, +0.088]); pushing −0.013 [−0.031, +0.006]
  and stacking2 +0.012 [−0.020, +0.044].
- **Known weakness:** life 4 fails pick-and-place's default world (P0 0.10). Every one of its candidates there is
  a variant of a grip recalled from picking's practice, and around it the outcome is chaotic.
- **Next:**
  1. the judge with task-aware recall (`MU_RECALL_TASK`), pre-registered on all four tasks;
  2. the final declared run on a fresh lockbox (ADR-E78);
  3. the judge on Meta-World (ADR-E83);
  4. a judge of trees for stacking2.

**Review (OBS 5.287):**
- The judge is per-task tuning, not the felt understanding this record claims: a judge blind to the scene does as
  well, it is keyed by the task's name and graded by the benchmark's score, and a judge from other tasks gains nothing.
- "The configuration from now on" above is therefore suspended until Dawit decides. It stays available as a disclosed
  comparison arm.
- The proposed successor learns what a grip does to the block and the body, across tasks, and must pass a transfer
  gate. Task-aware recall is withdrawn as the first next step.

## ADR-E88 — MU rebuilt on one learned forecast of its own felt future ("felt funnels", MU-F); the ICML headline moves to OGBench's cubes (2026-11-23; proposed, awaiting Dawit)

**Dawit (2026-11-22):** *"how can we SIGNFICIANTLY IMPROVE? when doing so, use math, and be really good thinking. we
can even fix our idea if necessary, but again, i want to be innovative, and something new bugt very efficient and
effective. i can borrow you some gpu if needed"*. Standing rules: *"any additions that biases the mnaipulation task is
bad"*; *"additions that are NECESSARY for it to learn and be intelligent is understandable"*; *"headline is okay to
drop as long as we can find better and better results"*.

**Context** (OBS 5.292, 5.293):
- **The parts have nothing to flip.** CausalWorld's choices come from `subgoals()`, a six-phase machine and 89 `MU_*`
  switches. By the performance-difference lemma, J(with) − J(without) = (1/(1−γ))·E[1{the choice flips}·A], so a part
  pays only where it changes a choice. With designed skills the gut buys −0.026 and +0.003 and the parent −0.053; with
  learned skills, +0.163 and +0.081.
- **No recovery.** Pick-and-place finishes q + (1−q)·p_r with q = 0.25 and p_r = 0.03. Perfect choice among today's
  candidates caps P0–P4 at about 0.58–0.64.
- **Chaos.** The relay squeeze turns 8.7 µm into a different outcome (amplification ≥ 1.1×10³), so imagination ranks
  near-identical grips at chance.
- **Without the per-task judge MU is below the bar.**
  - PV2's pick-and-place is 0.355 [0.333, 0.377]. That is below the 0.400 of the best agent chosen per protocol over
    the 12 protocols, and at best level with SAC's 0.376.
  - 0.430 and 0.451 use a judge keyed by the task's name (ADR-E87, review).
  - ML45 depends on the repeat: 0.749 needs identical resets (0.492 without it), and the declared 0.847 scores 0.587
    without it. The five test tasks were measured on 14 occasions (OBS 5.293).
- **The field has moved.** CausalWorld is dormant. On OGBench with the standard play data, value-based RL reaches at
  most 23 on cube-triple and 4 on cube-quadruple (QSO, Oct 2026, Table 2: QC 23 [19, 27], QSO 4 [4, 5]). Compositional
  planners report 75 ± 12 and 82 ± 11 (C-MCTD, NeurIPS 2025), 60 and 55 with 2000-step episodes (RCD), and 40 and 24
  (MCTD-Replan). The ICML plan's H4 ("three cubes ≥ 30%, four ≥ 10%") and the gate "cube-double ≥ 40" are out of date.
- **A design panel** (OBS 5.293) wrote three independent redesigns and merged them. A red team then attacked the merge
  on novelty, on Dawit's rules and on feasibility: 43 points (3 fatal, 23 major, 17 minor). The plan was revised: 40
  points accepted, 3 in part. The plan is `docs/MU_F_PLAN.md`.

**Decision (proposed):**
1. **One forecast, learned from reward-free play, failures included.**
   - For each contact event MU could start (move object i to target g, or press button j), with parameters θ from its
     own policy, the forecast F_e(y, τ | s, θ) gives three chances: success (✓), a failure it can retry (✗), or
     undoing finished work (✗!). It also gives the time each takes (33 bins, and "never").
   - It is a 5-member ensemble, calibrated on a held-out 5% of the play data.
   - An innate contact-event grammar, fixed before the data are seen, reads events, outcomes and intended targets (the
     release point) from observations.
   - About 0.61M learned numbers in all, memories counted.
2. **Plans compose forecasts against the deadline.** A plan σ scores
   P̂(σ) = Pr[Σ_k T_k ≤ H_left] · Π_k (1 − d_k) · S_k(m_k).
   - T_k is convolved from the duration forecasts, and d_k is the damage chance.
   - Retries are correlated within a world: S(m) = 1 − B(α, β + m)/B(α, β), with α = p(1/ρ − 1) and
     β = (1 − p)(1/ρ − 1). So the retry after f failures succeeds with α/(α + β + f).
   - Every term is a lower-confidence value. This is offline pessimism, and the paper calls it that.
   - MU re-plans after every event and every interruption, so recovery comes by construction.
3. **Acting.** A flow policy proposes 16 five-step chunks for the chosen event. A chunk critic, smoothed over execution
   noise within the data's support, picks one.
4. **The three parts are readings of this one loop.** The paper presents them as functional interpretations, not as
   its novelty.
   - **Emotion.**
     - Valence δ_t = μ_{t−1} − 1 − μ_t is the TD error of time-to-go, μ_t = E[min(T, H_left)].
     - Frustration is the evidence S_t = max(0, S_{t−1} + ln f_✗(δ_t)/f_✓(δ_t)) that an attempt is failing. It ends the
       attempt when continuing is forecast to be worse than re-planning. This is option interruption, with no tuned
       threshold.
     - Fear is the forecast damage Π(1 − d_k) inside P̂.
     - The gut is the smoothed re-ranking.
     - Markers are one-shot updates within the episode.
   - **Isomorphic thinking.**
     - One funnel, in the frames of the object and its support, serves every cube, every stack level and any number of
       objects. So cube-octuple runs zero-shot on quadruple's model.
     - Two declared jump operators re-describe a stuck problem: J1 parks a blocker; J2 treats presses that commute and
       undo themselves as a set.
   - **The parent** answers the child's calls from the child's own state. Offline OGBench has no parent, so it is tested
     at NeurIPS, against ThriftyDAgger, HG-DAgger and RaC at equal parent effort.
5. **Removed from the mind:**
   - `subgoals()`, the phase machine, the relay reflexes, the height clip and `LIFT_GUIDE`;
   - the per-task judge (`cw_judge.py`) and the 89 `MU_*` switches;
   - Meta-World's simulator-read senses;
   - practice valued by the task's fractional score.

   One YAML serves every environment and is hashed per run. No task or environment id reaches the mind, and a grep test
   checks it. All run-time memory is restored from a frozen, hashed snapshot at every evaluation episode, so "the repeat"
   cannot return.
6. **One objective everywhere:** P(all goal relations by the deadline). This withdraws stacking2's +0.15 to +0.18 from
   stopping after block 1, which CausalWorld's partial-credit score paid for.
7. **Benchmarks.**
   - **ICML:**
     - OGBench cube-double, cube-triple, cube-quadruple and puzzle-4x6, with state observations and oraclerep goals.
       MU-F is declared an oraclerep method.
     - The official protocol: 8 seeds × 5 goals × 50 rollouts × 3 final checkpoints, at 500/1000/1000/1000 steps.
     - Cube-octuple zero-shot (1500 steps), run once, with no bar.
     - Secondary tracks: the -noisy datasets; a perturbation test, in which one finished cube is moved mid-episode; data
       scaling, from 0.5M to 5M against DQC at 100M; and MU-F under the planners' 2000-step protocol.
   - **Baselines**, re-run under the same protocol with equal tuning (≥ 8 configurations × 2 seeds each, with GPU-hours
     reported):
     - DQC, SHARSA and GCIQL on oraclerep;
     - object-token SHARSA and GCIQL on MU-F's encoder;
     - C-MCTD or MCTD, and RCD or CompDiffuser, under both protocols if their code runs; otherwise their published rows,
       flagged;
     - HECRL;
     - STAP-style, NSRT-style and SHARSA-executor controls, built in our stack.

     A ledger lists every method's designed parts.
   - **Lockbox:**
     - a generated suite of ≥ 200 goals per environment (≥ 50 per structure class);
     - its generator is frozen on Dec 27 and seeded by a public beacon's Jan 4 pulse;
     - the official goals were read while J1 and J2 were chosen, so they form a standard table, not a lockbox.
   - **NeurIPS (May):**
     - CausalWorld's 12 protocols under the one objective, on a fresh lockbox with lives resampled;
     - ML45, labelled contaminated, with an untouched suite;
     - LIBERO-RECOVER and LIBERO-PRO, ported to state, against same-state baselines;
     - the parent;
     - schemas, analogy and the price of thought.
8. **Claims at ICML.** Comparisons are paired by common random numbers and Holm-corrected. C5 is tested by equivalence
   (TOST).
   - **C1:** MU-F against the best re-run structure-matched baseline on quadruple, on official and generated goals.
   - **C2:** the failure branches (r, d, τ) against a STAP-style product Π p_k, on the same events and data.
   - **C3:** the forecast against a SHARSA executor under MU-F's planner.
   - **C4:** the fast emotion, whole, against the strongest conventional arms: abort by a threshold on p̂, tabu or
     Thompson retry, plain argmax, and d = 0. Predicted: −3 [−6, −1] points on quadruple.
   - **C5:** five settings derived from the forecast score within 2 points of a tuned 5-point sweep.

   **Flip accounting** splits each lesion into the choices it changes: ΔJ = E_{π_full}[Σ_t 1{flip_t}·A^{lesion}]. The
   advantage is measured by branching both choices from saved MuJoCo states, and the flips must sum to the lesion
   within its CI.

**Gates** (pass or fail, written before any run):
- **R0** (week 1, CPU, minutes). OGBench's closed-loop CubeMarkovOracle with 300 forced drops and 100 stack placements
  offset 2–3 cm.
  - Pass: recovery within 200 steps κ̂ ≥ 0.5, and unrecoverable ĉ ≤ 0.15.
  - The retry ICC is measured and enters S(m).
- **G0.** Failure labels from observations agree ≥ 90% with 100 regenerated episodes that log the oracle's targets,
  with ≥ 100 failures per pooled family. **G0b:** GCIQL reproduces 40 ± 5 on cube-double.
- **G1** (Dec 6). 200 trials per event type.
  - Pass: table ≥ 0.88; ≥ 0.80 onto 1-, 2- and 3-stacks, from a stack top, beside a neighbour within 4.5 cm, after a
    failure, and at the workspace edges; retry ≥ 0.5.
  - **G2:** Brier skill ≥ 0.3, and chain reliability within 0.05 per decile.
  - The Monte Carlo is refit and the predictions pre-registered on Dec 6.
- **G3** (Dec 13).
  - ≥ 95% of 100 abstract problems solved.
  - Development triple ≥ 60 and quadruple ≥ 50.
  - Pessimism rejects ≥ 95% of covered-cube lifts and mid-air placements, and admits ≥ 90% of in-distribution events.
    Otherwise the declared support and solidity knowledge becomes a disclosed filter.
- **G4** (Dec 20).
  - P(finish | first try failed) ≥ 0.5.
  - The fair emotion lesion costs ≥ 2 points, with a paired CI excluding 0.
  - C5 holds on development goals.
  - Development puzzle ≥ 50.
- **Dec 20, the tier rule**, on the projected development quadruple score:
  - **A, ≥ 88:** the headline is beating the best standard-data planner by 8 under a stricter protocol, with no
    scripted primitives.
  - **B, 75–88:** frontier composition with fewer designed parts, plus robustness, self-calibration, one configuration,
    speed and data scaling.
  - **Below 75:** NeurIPS first.
- **Dec 27:** one YAML frozen for every environment. **Jan 4–10:** the lockbox run, once. Abstract Jan 21, paper Jan 26.

**Forecasts.** These are priors, not results (`Step 1/scripts/mu_f_plan/`). The weights on the three cases are
subjective: 0.30 "G1 and R0 pass", 0.15 "G1 passes, R0 fails", 0.55 "G1 fails".
- Quadruple: median 80 [10–90%: 49, 93], and 93 [90, 95] if G1 and R0 pass. Triple: 88 [63, 96]. Octuple: about 25
  (10–50).
- **The fast emotion's fair lesion is small on play data:** −2.7 [−4.4, −0.9] on quadruple and −6.9 on octuple. It grows
  to −4.7 as first tries get 0.15 worse. Re-planning carries most of the margin (−18 without it on quadruple).
- P(tier A) 0.1–0.2; P(at least tier B) 0.25–0.4.
- P(a complete ICML deliverable by Jan 26) 0.3–0.45. The feasibility reviewer put the uncut scope at 0.1–0.2.

**Compute.**
- About 1,570–1,930 GPU-hours and 4,850 CPU core-hours: about 16–20 days of 4 GPUs between Dec 1 and Jan 17.
- More than half of it is for baselines at equal tuning.
- Rented: $790–2,900, plus $100–250 of CPU.
- Engineering time binds, not GPUs. Week 1 needs only CPU and about 5 GPU-hours.

**Disclosures** (they stand in the paper):
- The official OGBench goals were read (the task encodings, `lightsout.py`) before J1 and J2 were chosen.
- **CausalWorld's lockbox worlds 0–399 (ADR-E78) are spent.**
  - They went on eight declared measurements of pushing and picking, 50 worlds a protocol and five lives each: 0–49
    (OBS 5.218–5.219, 5.232), 50–99 (5.233), 100–149 (5.242), 150–199 (5.244), 200–249 (5.246), 250–299 (5.249),
    300–349 (5.263) and 350–399 (5.270).
  - ADR-E78 counted three of them and kept the worlds from 300 on for the final run.
  - Unused lockbox worlds now start at 400.
  - Pick-and-place and stacking2 have never been measured on a lockbox.
- **Withdrawn:**
  - "certified": the bounds are marginal, and the word is "calibrated";
  - "the first affect that buys success";
  - "not trained on task reward";
  - "2.04× faster than any timeout": CUSUM's optimality needs independent increments.

**What it replaces, if accepted:**
- ADR-E58's benchmark set and results H1–H6. CausalWorld and ML45 move to NeurIPS.
- ADR-E87's configuration, which stays a disclosed comparison arm.
- The box-G queue (`MU_REACH_SOLID`, recorded practice TR2, ablations), which tests the designed mind. It is paused, and
  its budget is not to be spent.

**Decisions for Dawit:**
1. **Narrower claims about the three parts at ICML:**
   - the felt forecast (C2, C3);
   - a small but necessary fast emotion (C4);
   - self-calibration (C5);
   - isomorphic thinking, shown as one funnel for every object count (octuple) and as compute savings;
   - the parent, at NeurIPS.

   *Recommended: yes.*
2. **ICML as a gated attempt**, with NeurIPS the main target. Go only if R0 and G1 pass, or if development quadruple
   projects ≥ 75 on Dec 20. *Recommended: yes.*
3. **One objective on every benchmark:** P(all goal relations by the deadline). *Recommended: yes.*
4. **A filter, if preconditions do not emerge (G3):** the declared support and solidity knowledge becomes a hard
   filter, disclosed. *Recommended: yes, pre-registered now.*
5. **GPUs:** 4 GPUs for about 16–20 days of use between Dec 1 and Jan 17, with a many-core CPU machine. Otherwise,
   rent, or follow the cut order.

**Consequences:**
- The paper's story changes, from "a human-like mind on three robots" to "composition and recovery from reward-free
  play by a felt forecast". It is told on the benchmark where long-horizon manipulation is compared now.
- Each part must earn its place by flip accounting under fair lesions. A null lesion is reported as null.
- Cut order if behind: the noisy track, data scaling, perturbation, octuple, the puzzle; then NeurIPS.
