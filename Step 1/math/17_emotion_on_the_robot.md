# math/17 — Emotion that emerges on the robot: a body it can lose, a parent who answers, limited time to think

Dawit Chun · 2026-10-11 · concerns ADR-E53, IDEA.md §0, math/01, 02, 10, 13

## 0. Why the CausalWorld emotion so far is not the thesis

IDEA.md §0: emotions *"are not designed in. They emerge when an agent (1) has a body it can lose, (2) lives in a world
that shifts under it, (3) must talk to a parent through a narrow channel, and later (4) has limited time to think."*

The grid-world line built exactly that. The child had energy, damage and death, a parent who answers its call, and an
affect bottleneck z shaped only by its use. It passed P1–P4 (OBS 5.43), honest distress (OBS 5.30), and anxiety that pays
on a polished table (OBS 5.81).

On CausalWorld (ADR-E52, point 4) emotion was instead four designed rules carrying emotion names: surprise =
prediction error, arousal = its running mean, caution = a penalty on ensemble disagreement, frustration = a stall timer
that fires the jump.
- **None of the four pressures exists there.** The robot has no body budget, cannot be hurt and cannot die; the parent
  run was stopped (OBS 5.108); the world shifts only between episodes; thinking is free.
- **So there is nothing for an emotion to be about.** A designed modulator competes with a planner that already does its
  job, and is worth +0.006 [−0.004, +0.017] (OBS 5.113).

This note specifies the robot version of the thesis. The constraint of ADR-E52 stands: no reward-trained policy, no
policy gradient, no bootstrapped value function. Emotion learns by *predicting the body*, and its use is learned by
*predicting what its own mental acts do to the body*.

## 1. The body (interoception), inside MU; CausalWorld untouched

Per robot: energy $e\in[0,1]$, wear per finger $w\in[0,1]^3$, touch $c\in\mathbb R^3$ (contact normal force per
fingertip), age $a$. Per control step:

$$e_{t+1}=\operatorname{clip}\big(e_t-\delta_0-\kappa_m E_t-\kappa_t\Theta_t+\kappa_f F_t-\kappa_c\,\text{call}_t+\text{fed}_t,\ 0,1\big)$$

- **Effort** $E_t=\sum_f\|\tau_f\|^2/\tau_{\text{ref}}^2$: the joint torques of finger $f$, read from the simulator
  (pybullet `getJointState`). Fallback: the commanded offset, $\sum_f\|a_f-x_f\|^2/\text{STEP\_MAX}^2$, since under
  position control the offset is the force.
- **Thinking** $\Theta_t$ = the member-step transitions imagined this step ÷ 115,200, the current default (400 plans × 4
  rounds × 24 steps × 3 members). Pressure (4): imagination costs energy, as the brain's 20% of the body's budget does.
- **Food** $F_t$ = the fractional success at $t$: the cube on its goal feeds MU. The goal is where food is. This is the
  only link between the task and the body.
- **Wear:**
  $$w_{f,t+1}=\operatorname{clip}\big(w_{f,t}+\kappa_w\max(0,\|\phi_f\|-\phi_{\text{comfort}})/\phi_{\text{ref}}+\kappa_i\,\text{impact}_f-\eta\,\mathbb 1[\text{finger unloaded}],\ 0,1\big),$$
  where $\phi_f$ is the contact force and an impact is a fingertip hitting the floor, the wall or the cube faster than
  $v_{\text{imp}}$.
- **Pain as lost capacity** (math/01). MU's body layer executes finger $f$'s command as
  $x_f+(1-c_w w_f)(a_f-x_f)$: a worn finger is weaker. Theorem 1 of math/01 gives injury negative value with no penalty
  term. The body model (the body half of the felt context, U1b) must notice its own change.
- **Drive and death.** Drive is $D=\tfrac12\big[(1-e)^2+\overline{w^2}\big]\in[0,1]$. Death comes at $e=0$ or
  $\max_f w_f=1$: terminal $D=1$, no penalty term (math/02, Proposition 1 and Corollary 2: no incentive to die).
- **Lives and days.**
  - In learning, a robot's life is the run of episodes in one simulator slot. The body carries over, and a rest between
    episodes heals wear by $\rho_h$ with no food.
  - A death ends the life, and the slot starts a newborn ($a=0$) at the next episode.
  - The mind (world model, affect weights) is shared by all bodies, as now; each body has its own $z$.
- **Tests:** every protocol episode starts from a standard body ($e=0.7$, $w=0$, adult). Both arms of every comparison
  face the same body, and CausalWorld's metric is unchanged. The body-free score (0.892) stays the benchmark reference.

**Calibration targets.** These are met by a calibration life with fixed mental settings, and the κ's are frozen in OBS
before any test:
1. A robot thinking at the default every step and succeeding at the life's average rate breaks even, $\mathbb E\Delta e\approx0$.
2. A robot that neither moves nor thinks starves in about 4 episodes ($\delta_0$).
3. ~~Default thinking costs about as much energy as a typical push: $\kappa_t\approx\kappa_m\,\mathbb E[E\mid\text{push}]$.~~
   **Default thinking costs a tenth of the basal drain, $\kappa_t=0.1\,\delta_0$** (OBS 5.135), as effortful thought
   costs an animal a small share of its metabolism. Priced like a push, thinking made the body indifferent at the
   margin (the food a better plan earns barely paid for it), and in hard worlds a hungry MU saved energy by thinking
   lightly and failed more: a scarcity trap. Food is recalibrated with it, so each task still breaks even at its
   default success (item 4).
4. $\phi_{\text{comfort}}$ is the reflex's median grip force, so a whole episode of hard holding costs about 0.1 wear on
   the gripping fingers.
5. 5–20% of lives end in death during learning: enough to matter, not a massacre.

## 2. Emotion: the affect system, a learned forecast of the body (allostasis)

$h_t=\text{GRU}(h_{t-1},x_t)$. The bottleneck is $z_t=[z^{\text{fast}}_t\in\mathbb R^2,\ z^{\text{slow}}_t\in\mathbb R^6]$,
with $z^{\text{slow}}_t=(1-\alpha)z^{\text{slow}}_{t-1}+\alpha W_sh_t$ and $\alpha=0.05$: feelings into moods, as in the
grid world (FDR §3).

Inputs $x_t$:
- interoception: $e_t, w_t, c_t, \Delta e_t$;
- the body model's and the world model's prediction errors, separately (knowing itself: what changed in me against what
  changed in the world);
- progress $\pi_t$: imagined minus realized goal error (promised against given);
- the last mental action $m_{t-1}$;
- the parent's message $s^P_t$;
- age $a_t$.

**Objective.** Self-supervised. No reward is maximized and no label is given:

$$\mathcal L_{\text{aff}}=\sum_{k\in\{1,10,50,250\}}\mathbb E\big[(\hat D_k(z_t,m_t)-D_{t+k})^2\big]
+\operatorname{BCE}\big(\hat p_w(z_t,m_t),\ \mathbb 1[\text{wear rises within 10}]\big)
+\operatorname{BCE}\big(\hat p_\dagger(z_t,m_t),\ \mathbb 1[\text{death within 250}]\big).$$

$D_{t+k}$ is the realized drive, 1 after death. The forecasts read only $z$ and the mental action, so the bottleneck must
carry whatever matters for the body's future. The forecast is an ensemble of 5 heads; their spread is $\hat\sigma$.

**Designed and emergent.**
- *Designed:* what can be lost (the body), what is sensed (the inputs), the bottleneck, and the task of predicting the
  body.
- *Emergent:* which situations move $z$; which dimensions become fast or slow; what $z$ comes to encode (valence,
  arousal, threat, loss, need); how $z$ comes to drive mental acts (§3b).
- This is the brain as it is thought to work: emotion as the brain's prediction of its body's needs (Sterling 2012
  allostasis; Barrett 2017; Seth 2013).

**On "no value function" (ADR-E52).** $\hat D_k$ forecasts the body's own variables by direct regression on realized
outcomes. It uses no reward, no bootstrapped TD target, and never chooses a motor action; imagination does that. It is
functionally close to a value, and that is deliberate: it is the allostatic forecast. **Decision point for Dawit.**

## 3. Use: imagination valued by the body, and mental acts

**3a. Body-valued imagination.**
- The world model gains an interoceptive head. For every imagined step it predicts effort, contact force (hence wear)
  and food (from the predicted cube pose against the goal).
- So each plan has an imagined drive change $\Delta\hat D$, and plan cost is
  $J=J_{\text{task}}+\lambda_{\text{body}}\,\Delta\hat D$.
- The body sets the weights by itself. By convexity, $\partial D/\partial e=-(1-e)$: a hungry MU values food (success)
  and thrift more, and a worn finger makes force expensive.
- $\lambda_{\text{body}}$ is one calibrated constant.

**3b. Mental acts.** The knobs are designed, as the brain's neuromodulator systems are (Doya 2002: neuromodulators set
learning rate, exploration, horizon). Their use is learned. Every $k=10$ steps each robot chooses
$m=(m_{\text{think}},m_{\text{risk}},m_{\text{plast}},m_{\text{commit}},m_{\text{social}},m_{\text{jump}})$:

| knob | options | what it does |
|---|---|---|
| think | 100×2 · 400×4 · 1000×6 plans × rounds | how much to imagine; costs energy through $\Theta$ |
| risk | curious −1 · 0 · cautious +1 | sign and weight of ensemble disagreement in the plan cost |
| plasticity | calm 0.01 · fast 0.05 | how fast the felt context follows surprise |
| commit | free · hold | hold: grip set-point at least 8 mm (the grip that lifts in OBS 5.114's plan grid; 4 mm until OBS 5.121) and the plan mean carried over undamped: the persistent grip intention of OBS 5.114, switched on by emotion |
| social | silent · call | one call (one bit) at the decision; costs $\kappa_c$ once; §4 |
| jump | stay · let go | let go and approach anew, aimed by counterfactual imagination |

**The choice.**

$$m_t=\arg\min_m \bar D^{(h)}(z_t,m),\qquad h=\begin{cases}\text{one head drawn at random} & \text{with chance } \rho(a_t)\\
\text{the heads' mean} & \text{otherwise}\end{cases},\qquad
\bar D=\tfrac13\big(\hat D_{10}+\hat D_{50}+\hat D_{250}\big),\quad \hat D_h(z,m)=g_0(z)+\textstyle\sum_jg_j(z,m_j).$$

- **Over the life's time scales (OBS 5.121; $\hat D_{10}$ alone until then).** Thinking costs energy at once, but the
  food that better plans bring comes over tens to hundreds of steps. A 10-step forecast sees the cost of thinking and
  not its use. Allostasis is anticipation at every scale the body has.

- The heads are fitted to what MU's own past mental acts did to its body. **What an act does is learned only from
  experiments** (OBS 5.137). In life, each act of each decision is, with chance $q=0.1$ (0.2 before the first fit),
  drawn at random and flagged; $g_j$ learns from the decisions where act $j$ was such an experiment, and $g_0$ from
  everything. Acts emotion chooses itself depend on how things are going, so their outcomes confound the act with the
  situation: a robot thinks lightly when its plan has settled and deeply when it struggles, so light thinking looks
  good and deep thinking bad, whatever they do. Drawn at random, an act's outcome is its own (a randomized trial inside
  one life). This is knowing itself, applied to its own mind, done as a scientist would: by intervening.
- **Feeling its own plan** (OBS 5.126). Emotion also hears how much the last round of imagination still improved the
  plan, relative to its cost: the marginal value of thinking more, the quantity rational metareasoning estimates
  (Lieder & Griffiths 2017), here felt rather than computed, like a metacognitive feeling of not yet knowing (Koriat
  2007). Without it, emotion could only learn that thinking pays from the body's slow returns, and in the familiar
  worlds of its life the default plan is nearly always settled. So it learned thrift, and kept it in unfamiliar worlds
  where it fails (OBS 5.125).
- **Exploration by posterior sampling** (Osband et al. 2016; until OBS 5.123, an optimism bonus $-\beta(a)\hat\sigma$).
  A young MU acts on one of its beliefs drawn at random, with $\rho(a)=e^{-a/750}$; a grown one acts on their mean.
  Pure chance is only a floor: 5% per factor when newborn, 1% grown (20% until OBS 5.129, which made newborns let
  go of held cubes and call at random). A hold never lets go in the same decision.
  It explores where its beliefs disagree. The optimism bonus had pulled every newborn toward the act it knew least:
  calls, whose worth to a fed newborn is a near-tie with a wide spread. Deaths made the population ever newborn, so
  fed robots called on 67% of decisions.
- Thinking is chosen like a meal: worth its energy only where it pays. This is the expected value of control (Shenhav et
  al. 2013) and rational metareasoning (Lieder & Griffiths 2017), learned here rather than computed.
- **Hold.** A drop costs the food the held cube would have brought and the effort already spent. If MU learns when
  holding pays, from what drops did to its body, fear of dropping has emerged, not been coded.

## 4. The parent (math/10 carried to the robot)

Generation 0's parent is a designed one: it learns when and how to tend, but it is not an MU. From generation 1 on,
the parent is the grown MU of the generation before.

- **The call** is one bit, sent at a decision, and costs the child $\kappa_c$ energy. The parent receives the bit and
  the child's age, and never sees the child's body: the narrow channel.
- **Tending.** The parent chooses one of three:
  - *feed:* a meal; the child eats $f(1-e)$ of it, half its hunger ($f=0.5$; a fixed $+0.15$ until OBS 5.121);
  - *soothe:* wear heals 3× faster for 50 steps;
  - *guide:* take the child's hand for $T_g=90$ steps through a skill (approach, grasp, lift: the grasp program,
    started at rest, lifts at step 67; with 40 steps until OBS 5.130 the guided hand never lifted). Generation 0 guides with CausalWorld's grasp
    program for picking and with a grown pushing MU's plans for pushing; generation ≥1 is guided by the grown MU parent.
    Guidance happens only in learning, never at test.
- **When to tend.** The parent tends when the child's predicted relief exceeds the care cost, which rises with the
  child's age, $\lambda(a)=\lambda_0+(\lambda_1-\lambda_0)a$ (math/10 §2). Relief is predicted from its own record of
  past tending, with no policy gradient. Weaning is learned, not scheduled.
  - **The record is kept per scene** (OBS 5.132). The parent never sees the child's body, but it is in the scene
    (it guides the hand there), so it knows where the child is: a meal saves a starving picker and barely matters to
    a fed pusher. With one record for both tasks, it learned meals from fed pushers and only guided starving pickers.
  - **Relief is what the care itself did to the child's body** (math/10 §2's immediate relief; OBS 5.123):
    - for a meal, the drive it removed at once;
    - for soothing, the drive its extra healing removed;
    - for guiding, the drive the food eaten in the guided steps removed.
  - It is not the child's drive some steps later. That mixes in the child's own decline, and counts a death the care
    could not prevent, so the parent learned that feeding starving pickers does not help and stopped answering
    them (OBS 5.122–5.123).
- **Honest calls (corrected in OBS 5.121; costs set in OBS 5.124).** A call costs $\kappa_c=0.03$ energy. A feed
  is a meal of which the child eats a share $f=0.5$ of its own hunger, $f(1-e)$. Its body, not the parent, sets
  the intake, so the narrow channel holds. Answered with a feed at probability $p$, a call pays in expectation when
  $p\,f(1-e)>\kappa_c$: below $e^*=1-\kappa_c/(pf)$. The benefit grows with need and the cost does not: the single
  crossing of costly signalling.
  - As the parent weans, $p$ falls and the line moves. At $p=1$, almost every child gains ($e^*=0.94$); at $p=0.3$,
    only $e<0.8$; at $p=0.1$, only $e<0.4$; below $p=0.06$, no one. So honesty grows with weaning, as math/10 meant.
  - $\kappa_c=0.10$ (OBS 5.121) made one unanswered call deadly near starvation. After a generous first round, the
    children called on about 90% of decisions, and 179 of 256 died in round 2 (OBS 5.124).
  - *Why the first window was wrong.* It (and math/10 §3, from which it came) priced the cost and the benefit
    separately at the same $e$. With a fixed feed both are energy, so convex drive alone cannot separate the needy
    from the sated.
- **Someone is there** (OBS 5.124). In learning, a child's parent is away in 30% of episodes, per robot. The child
  sees whether someone is there (one input), and calls when away go unanswered. At test and in tracking, no one is
  there. Without this, the child never learns what calling alone is worth, and a grown MU that still calls at test
  starves itself while the fixed arm never calls.
- **The parent's own exploration** fades as it hears children of an age: $\epsilon_b=\epsilon/(1+n_b/50)$, with
  $n_b$ the calls heard in age band $b$. Chance care is no free lunch for a grown child, and weaning stays learned.
- **Social referencing** (generation ≥1). The parent's own forecast $\hat D_{10}$ of the child's scene reaches the
  child's $x_t$ as one number. ADR-E43 showed no effect in the grid world; here the parent has something to know that
  the child does not.
- **Generations.** The grown child of generation $g$ is the parent of $g+1$. Nothing is copied; every child is born
  fresh. The bet of IDEA §0: the regulation the parent provides from outside, the child's $z$ comes to provide from
  inside.

**The shifting world** (pressure 2). In learning, but never at test, CausalWorld's do-interventions change mass,
friction or the fingers' own masses in the middle of an episode, so surprise has something to signal.

## 5. Predictions

Thresholds are proposed here and frozen in OBS before the first run. Held-out data: the life's last practice rounds and
the tests. Paired 95% bootstrap intervals over robots × episodes.

**A. Emergence without ground truth** (IDEA §7, adapted):
- **A1 slow:** lag-20 autocorrelation of $z^{\text{slow}}$ ≥ 0.5, and ≥ 0.2 above that of the mental-act logits.
- **A2 valenced:** with $v$ fitted on one split, $|\operatorname{corr}(z\cdot v,\ \bar D_{t:t+50})|\ge0.3$ on the other,
  after residualizing both on current interoception (partial correlation). Inherited energy is not evidence.
- **A3 appraisal-triggered:** $\|\Delta z\|$ in the 10 steps after (i) a held cube's drop, (ii) a mid-episode change of
  physics, (iii) a wear onset, against matched windows. Cohen's $d\ge0.8$ for at least 2 of 3.
- **A4 causal:** clamping $z$ along $v$ at ±2 SD shifts the mental acts (think, risk, hold, call) in opposite directions,
  by ≥ 30% relative.

**B. Use (lesion at test:** $z$ clamped to its mean, or shuffled across robots):
- **B1:** pushing P0–P11 falls (CI upper bound < 0), and more in space B than in space A.
- **B2:** picking falls.

**C. Emotion buys performance** (the paper's claim):
- **C1:** at equal mean compute, MU with emotion − MU with the fixed default mental settings: pushing ≥ +0.02 overall and
  ≥ +0.04 in space B (CI lower bound > 0).
  - **C1′:** or the same score (within 0.01) at ≤ 60% of the compute.
- **C2:** picking ≥ 0.15 over P0–P11 (now 0.065).

**D. The falsifier (IDEA §0).** An invulnerable body: no death, no wear, free thinking. A2–A4 and B1 must fail. If they
pass equally, vulnerability is not what makes emotion here.

**E. The parent:**
- **E1:** calls emerge only where someone answers. With a parent who answers, the call rate when needy ($e<0.3$) is ≥
  3× the rate when sated; with one who never answers, there is no such difference.
- **E2:** the call rate falls with age (weaning).
- **E3:** with the guided hand, children lift on their own: ≥ 5 cm in ≥ 20% of picking tracking episodes by the end of
  the life (now 0%).

**F. Generations.** Generation-1 children, raised by a grown MU, reach generation 0's final tracking with ≥ 25% less
experience.

**G. Richer emotions, as signatures, not labels** (exploratory, reported):
- **G1 anticipation:** while holding, $z$ predicts a drop ≥ 5 steps ahead (AUC ≥ 0.7).
- **G2 persistence and giving up:** letting go depends on the predicted body budget; a fed MU persists longer.
- **G3 curiosity:** more imagination and negative risk in novel but safe states (high world surprise, low wear).

## 6. Stages and box time

| stage | where | what | time |
|---|---|---|---|
| S0 | Mac, unit tests in seconds | the body layer; the affect GRU and its forecasts; mental acts with per-robot thinking tiers (three planning groups per step, each its own recorded graph); the parent; `cw_server` reads joint torques and fingertip contact forces | no box |
| S1 | box | calibration life with fixed mental settings; κ's frozen in OBS | ~45 min |
| S2 | box | generation 0 with a parent: learning, then protocols with emotion and lesioned, emergence analyses, parent tests (A, B, C, E) | ~3 h |
| S3 | box | generation 1 (F, G) and the invulnerable control (D) | ~3 h |

Each stage is judged before the next is paid for.

## 7. Risks

- **Collapse.** If mental acts do not depend on $z$ (one setting wins everywhere), B fails honestly. Our data say needs
  differ: familiar against never-seen worlds, pushing against holding.
- **A trivial forecast** that reads only current energy. A2 is residualized against it.
- **The body may cost benchmark score.** Every test episode starts from the same standard body in both arms, and the
  body-free score stays the reference.
- **The guided hand.** In generation 0 it is CausalWorld's grasp program. It is declared, used in learning only, and
  never at test.
- **Thinking tiers** split each planning batch three ways. The GPU still runs one graph per tier (OBS 5.110), so the cost
  is bounded.

## 8. Memory in parallel with emotion, for manipulation (amendment, 2026-10-11)

Dawit: *"we are doing innovative boundary, and i hope emotions emerge and develop further with memory from IDEA.md to
make our robot extremely good at manipulation."* There is no prior work to follow, so the parts lean on what is known
of brains, the synthesis is ours, and every claim is a frozen prediction.

IDEA.md's foundation is **emotion and memory in parallel**: memory holds what touching each kind of thing did to the
body; emotion holds what matters to the body now, and when what is remembered may no longer be true. Each changes the
other (math/14; P1–P4 passed in MU-Bench, OBS 5.43). §1–§7 gave the robot the emotion half; this section gives it the
memory half and the links.

**What memory holds.** One-shot episodic records of touches, written once. A touch held at any moment by a guiding hand
teaches no grip (OBS 5.126): the grip memory would record is its own plan's, which was never executed. Its drop is still
felt.
- Each record holds:
  - the felt situation: the world half of the felt context (how heavy and slippery the cube felt), cube size, grip
    geometry;
  - the act: grip set-point, rise rate, the plan's first moves;
  - what it did to the body: food gained or lost, a drop, wear;
  - age.
- **Write strength is set by emotion** (salience ∝ |ΔD| and arousal). Emotionally arousing events are consolidated more
  strongly (McGaugh 2004): the cube that dropped is remembered.
- **Kinds (concepts).** Records cluster online by felt similarity into kinds. Per kind, memory keeps beliefs about
  consequences, such as the drop probability as a function of grip, and the grip that held.
  - They are updated with the change-point rate of math/14, $\eta=\Omega+(1-\Omega)v/(v+r)$ (Nassar et al. 2010). A
    first contact is believed, consistent ones are averaged, and a changed meaning is relearned in one contact.
- **Building on `cw_mu3.PlanMemory`.** The robot's existing plan memory (felt situation → moves → progress) is extended
  with the body's consequences and with kinds.

**The links.**
- **Memory → action (analogy; Johansson & Westling 1984).** Before lifting, MU sets its grip from the remembered kind,
  as people set grip force from sensorimotor memory before a lift. Recalled grips and plans seed imagination.
- **Memory → emotion.** The recalled consequence (the gut feeling $g$: what touching this does to my body) and memory's
  surprise $\Omega$ enter the affect inputs $x_t$. This is where anticipation can come from: fear before a slip,
  confidence before a known lift.
- **Emotion → memory: doubt.** Emotion sets each kind's change probability, $q=\sigma(w\cdot[h,z]+b)$, fitted by EM to
  memory's own surprises (math/14). After one betrayal (a mid-life shift of physics), doubt spreads and old grips are
  re-checked, not trusted. This is the polished-table anxiety that paid (OBS 5.80–5.81).

**Development: emotions growing richer with memory.**
- From birth: core affect, the forecast of the body.
- Once kinds form: object-specific feelings (this kind slips, so fear when gripping it again).
- From memory of the parent's answers: social feelings (calling this parent pays: trust).
- Across episodes: moods that shape strategy.
- Each stage is measurable (M below).

**Predictions, group M** (thresholds frozen in OBS before the first run; weights frozen where stated):
- **M1 one-shot:** after one drop of a cube of a felt kind, MU's next grip on that kind is ≥ 1 mm firmer, and its drops
  on the next encounter fall ≥ 50%. Weights frozen; memory off: no change.
- **M2 anticipatory grip (the Johansson–Westling signature):** once memory holds the kind, the grip set-point at lift
  onset correlates with the cube's true mass and friction, $r\ge0.5$. Memory off: $r<0.2$ until the first slip.
- **M3 double dissociation on the robot** (the P3 analog):
  - memory off loses M1–M2 but keeps body-state behaviour (thrift when hungry, care when worn);
  - emotion off keeps the remembered grips but loses that modulation and anticipation (G1).
- **M4 emotion tells memory:** after a mid-life change shared by all cubes, cutting the emotion → memory link slows
  recovery (CI), and the doubt over-generalizes to unchanged kinds (the P4b analog).
- **M5 development:** appraisal-triggered responses (A3) and anticipation (G1, AUC) grow with age as memory fills.
- **Manipulation payoff:** M1–M2 carry C2 (picking ≥ 0.15). Then pick-and-place and stacking2, where remembered kinds and
  anticipatory grips should matter most.

**S0 adds:** the memory records and kinds (extending `cw_mu3`), the three links, and frozen-weight evaluation hooks.
**S2 adds** M1–M4; **S3 adds** M5.

## 9. Refinements from the S0 checks (2026-10-11; OBS 5.116)

1. **Act effects are learned only where acts are chosen.** In $\hat D_k(z_t,m_t)=g_0(z_t)+\sum_jg_j(z_t)[m_j]$, the act
   terms count only at decision moments. There $z_t$ was formed before the act took effect. At other moments the act's
   effect is already visible in the inputs (the recent change of energy), so the forecast can explain the future
   without crediting the act. Each $g_j$ is centered across its options, and decision moments weigh 10× in the loss
   (they are a tenth of the steps).
2. **Training is counted in gradient steps** (1,500 per round; 3,000 at consolidation). An act's value depends on how
   MU feels, and learning that interaction took about 1,200 steps on synthetic lives, however little data a young MU
   has.
3. **The record's alignment.** Each record pairs the affect input that chose the acts with the acts then in force, and
   with the drive after the step. So $D_{t+k}$ is the drive after $k$ steps of those acts.
