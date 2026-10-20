# IDEA.md — IGEN emergent-affect line, to the technical detail

Dawit Chun · first draft 2026-09-21 · current design 2026-10-01 (the next section).
**The idea is Dawit Chun's** (MU: understanding through the body, felt memory, emotion, the parent across generations,
the MU jump).
Companions: `docs/ADR.md` (why), `docs/FDR.md` (requirements), `docs/OBS.md` (log),
`docs/BENCHMARK.md` (how we score), `docs/REFERENCES.md` (verified literature), `Step 1/math/` (what is proved
before code). **If a number here disagrees with `Step 1/configs/step1.yaml`, the yaml wins and this file gets corrected.**

---

## MU — the direction (Dawit, 2026-10-01)

**Goal.** Robots that understand the world the way people do — through their body, memory, emotion and experience,
and by seeing the new as the same pattern as the known — so they can manipulate as well as humans without massive
training or fine-tuning. Target: ICML 2027 (~January 22), NeurIPS 2027 (~May) as the fallback.

**The name.** In *Gödel, Escher, Bach*, the MU-puzzle cannot be solved from inside its rules; you only see that by stepping
outside the system. That is Hofstadter's picture of intelligence and §0's "stuck feeling that triggers the jump". The model
family is **MU models**; the first system is **MU-1** (`Step 1/math/16_mu.md`).

**What MU is — §0 of this file, built as a machine.**
- **Body as the source domain.** Every contact is described by what it did to me: force, slip, give, effort, damage,
  success.
- **Felt memory.** What each thing does, from one contact; re-learned at once when the world changes. *Built.*
- **Emotion.** What matters now, how far to trust memory, and when I am stuck. *Built in part.*
- **Analogy.** The new is mapped onto felt experience by structure; "alike" means *acts alike on my body*, so essences
  count, not surfaces; concepts may slip (left↔right, push↔pull, grasp↔pinch) as in Hofstadter's Copycat. *New: the
  breakthrough piece.*
- **The MU jump.** When emotion says "stuck", MU steps outside its framing: it re-maps, slips a concept, switches movement,
  or calls the parent. *New.*
- **Motor schemas.** A small vocabulary of movements with parameters (reach, grasp, lift, push, twist).
- **Parent.** Answers honest calls for help and weans. *Built.*

**How it acts.** Feel each candidate movement by analogy to past felt experience; choose the one that feels best given
what matters now; act; feel the outcome; remember. If nothing feels right, jump. **No weight changes at deployment, no
reward function, no policy gradient:** value is what an outcome does to the body's needs, so energy matters more when
hungry and risk becomes acceptable only when the need is great (the energy-budget rule of animal foraging, emerging
rather than designed). Even the jump is chosen from felt memory of what jumping did before.
**What it is not:** a vision-language-action model, a big pretrained policy, or "a policy plus memory" or "a policy plus a
value function". It aims at millions of parameters, not billions. The brain is not small (≈ 86 billion neurons); what
people lack is internet-scale data, so the claim is learning from little experience through structure, not small brains.

**Where it is shown — simulation first, as TD3 did.**
1. The grid: mechanisms and lesions.
2. **MU-Bench**, a MuJoCo tabletop arm with objects whose physical properties vision cannot see: fragile, heavy,
   slippery, hot, springy.
3. A low-cost arm, as a bonus.

**Pre-registered predictions** (math/16 §5):
- **M1:** a never-seen object is handled within ≤ 2 tries.
- **M2:** analogy makes the first try safer.
- **M3:** recovery within ≤ 2 tries when an object's properties change.
- **M4:** the jump rescues setups where the usual way fails.
- **M5:** memory, emotion and analogy can each be lesioned separately, and each loses only its own ability.

**The whole mind (ADR-E49, 2026-10-02): what understanding like a thoughtful person needs beyond MU-1.**
Dawit: *"really understand the world and have human-like reasoning or better — like a smart human — to know itself, know
the world."* MU-1 has the foundation: body as meaning, felt memory, emotion, imagination, and a first, thin analogy. Four
parts are missing; each comes with a test so that it is shown rather than claimed (math/16 §7).

| ability | what it is in MU | test |
|---|---|---|
| **Knowing itself** — Hofstadter's strange loop | MU learns its own body (not innate); predicts its own success or failure (knows what it does not know); tells what *it* caused from what the world did (two memories: of its actions and of things); watches its own failure patterns, which is what the jump acts on (Metacat) | calibration of its self-predictions; asks or explores exactly where its knowledge is thin; correct blame after a relabelled action vs a changed object |
| **Concepts** — kinds by essence | felt experiences cluster into kinds defined by what they do ("burns", "feeds", "blocks", "breaks if squeezed"), formed and split by surprise (rational categorisation, Anderson 1991); a new thing is understood by being placed into a kind | the kinds it forms vs the world's true kinds; one fact learned about a kind reaches every member |
| **Reasoning by structure** | relations ("food beside a hazard gives double"; "twisting opens") mapped across situations by structure mapping with slippage (Gentner; Copycat) and chained in imagination | relational transfer (lid:jar :: cap:bottle in felt terms); discovering a relational rule from a few cases |
| **Words grounded in feeling** — the parent | the parent names felt kinds; words get their meaning from the body (Harnad 1990), so MU can be told "hot!" and believe it before touching | the first contact with a named but never-touched thing is already careful |

**Substrate (ADR-E49): neural where the brain learns slowly, one-shot where it learns fast.** Neural networks for the
senses (camera, touch), for felt similarity ("alike = acts alike on my body"), for the body and world model used in
imagination, and for emotion's state. Memory is a neural memory over learned embeddings, **written in one shot** with Bayesian
uncertainty (the hippocampus), so recalling the nearest felt experiences *is* analogy. Emotion acts as neuromodulation,
gating how strongly experience is written and how boldly MU acts. Value from the body stays innate. No end-to-end giant
network, which would bring back slow learning and lose the separable systems that the double dissociation shows.

**Staging.**
- *MU-1* (the grid, now): the foundation, transparent.
- *MU-2* (MU-Bench, the January paper): neural senses, felt similarity, one-shot neural memory, a learned body model,
  knowing itself, concepts.
- *MU-3*: reasoning by structure and the parent's words.

"Better than a smart human" is not a one-paper claim. The aim is understanding that is human-*like* in kind and shown
step by step, and better where machines can be: a memory that is calibrated and does not forget.

## MU-3: making robots think (Dawit, 2026-10-17)

*"We need to make robots think, so any manipulation is possible. Human brains are extremely good. Intelligence is formed
through isomorphic thinking, emotions, and memory."* The brain is not small (about 86 billion neurons); its advantage is
structure: people learn manipulation from a handful of experiences by analogy, one-shot memory and feeling, not from
internet-scale data.

MU-3 (`Step 1/math/18_mu_thinks.md`, ADR-E55) makes that the way MU chooses what to do:
- **Analogy proposes:** a scene's structure is mapped onto felt episodes, so the new is the same pattern as the known.
- **Imagination tests:** the world and body models simulate a few mapped plans, not thousands of random ones.
- **Emotion steers:** gut feeling from memory, need, confidence, and frustration as the temperature of thought (the MU jump when stuck).
- **Memory keeps:** one-shot episodes; concepts of how to do things induced by comparing two successes.

Manipulation is a sentence of contact events (touch, squeeze, lift-off, touch-down, release), the same sentence in
picking, placing, stacking and towers, and for any robot body.

**How it is shown:** pre-registered tests that it
- understands (prediction across isomorphic tasks, counterfactuals, violation of expectation, hidden causes, never-seen tasks);
- knows itself (metacognitive sensitivity, knowing what it does not know, blaming its body or the world correctly, faithful explanations);
- is helped by emotion (lesions, dose–response, appraisal signatures, somatic markers).

All on standard robotics benchmarks (Meta-World, CausalWorld, MIKASA-Robo) against 2026 methods, with under 1M learned
parameters.

## MU thinks with feeling: gut feelings and isomorphic thinking (Dawit, 2026-10-20)

*"Robots that think will be a good future, not internet-sized models that are good world models ... two things I want
to extremely highlight in my idea: emotions (as well as gut feeling) and isomorphic thinking."* The three reasons are
brittleness, real understanding, and cost: data, adaptation and energy for robots that walk around freely.

MU carries a small model of reality, as Craik (1943) proposed, and thinks with it in two ways that teach each other
(`Step 1/math/19_thinking_with_feeling.md`, ADR-E59).

**Isomorphic thinking (slow):**
- MU runs thought experiments in its model ("if I push it, what moves? if that were gone, what falls? if I held this,
  could it push that?"). They give the scene's causal structure, with no relation designed.
- It maps that structure onto felt causal stories from its life, by systematicity and slippage, and the mapping gives
  both what to do and what to expect.
- Two compared successes become a schema.
- At an impasse it re-describes the scene (the MU jump).

**The gut and emotion (fast):**
- A felt-similarity space, grounded in the body, gives each option an instant felt value.
- It carries the somatic markers, the predicaments (what got me out of this feeling before), and goals felt from
  reward.
- Emotion decides fast or slow, how loosely to map, when to persist, re-describe or ask, and how strongly to remember.

**How they teach each other:** what reasoning finds becomes intuition. The gut's sense of "alike" shifts from
appearance to structure, as children's does: the relational shift, which is now a prediction (F2).

**First steps on a second robot (2026-10-20, OBS 5.160).** On Meta-World's Sawyer, the whole mind runs, with its thought
experiments still in a copy of the simulator rather than its learned models:
- it plays without reward, and remembers what its verbs did to things;
- in a task, it sees what the thing does, recalls the play story that maps onto it, and acts;
- when an approach gets stuck, it feels it, and its gut marks that approach for next time.
It played only in ML10's training scenes, then opened a drawer from a door's story and lifted a lever from a puck's.
On the five tasks it never played it reached 18 of 20 goals, with visible goals. Learned models and hidden goals come
next.

## MU-2 against this file (2026-10-08, after the MU-Bench suite) — what is built, what is missing

MU-2 is the manipulation mind on MU-Bench (a MuJoCo gripper; objects whose mass, friction and fragility vision cannot
see). Evidence: OBS 5.49–5.68; figures in `figures/suite_final/` (five tasks, every agent, unseen seeds), `figures/robot/` (its
real decisions, filmed), `figures/mind/` (the concepts it formed), `figures/emo/`, `figures/gen/`.

**Headline (OBS 5.68, five manipulation tasks, unseen seeds, pre-registered):**
- learns from its first objects (AUC@300 0.93 vs deep RL 0.34–0.74);
- breaks 20–1,000x fewer things while learning (≤ 1 per 3,000 on four tasks; grasp at the physics floor);
- adapts when the world changes;
- ends level with or above the best trained deep RL on every task.

| this file asks for | MU-2 now |
|---|---|
| felt memory, one-shot | built: competent after about 25 objects (PPO needs about 2,000) |
| concepts by essence, formed by surprise | built: 7 kinds formed by itself, purity 0.87; glass jars + eggs = "light, delicate" |
| analogy by feel, not looks | built: first-try +0.21 to +0.35 over looks-only on look-alikes. Deepened (OBS 5.78, development): what MU feels is compared with what every past case felt; "felt alike" is set by MU's own law (needs within half a level step); when the feel contradicts the looks MU doubts the looks and recalls what felt alike across kinds — changed-world first-try press 0.21 → 0.50, push 0.88 → 0.94; F1–F3 registered |
| knowing what it does not know | built in part: it feels first when its memories disagree, and (vigilance, OBS 5.71, development) after a genuine surprise; untried forces stay unknown |
| **emotion: how far to trust memory** | **built (E1 v2), the emotion that pays** (clean lesions, OBS 5.79): changed-world first-try +0.60 grasp, +0.59 twist, +0.71 press, +0.75 drawer (push n.s.); with E1 alone the changing-world AUC rises on all 5 tasks. Over a whole changing world the gain is small (+0.001 to +0.005; the old comparison arm, which also lacked the feel law, had overstated it as +0.009 to +0.017) |
| emotion: when I am stuck → the MU jump | built (E4): helped the first kettlebell in v1 (EM4); in the final mind it costs a little (E1 alone beats full emotion; no gain in a stable life, EL5 FAIL). A re-mapping jump ("slip a concept") was tried and did not pay (OBS 5.80) |
| emotion: caution that emerges | built (E3); inert on 10 seeds (OBS 5.79). A brittle-world test is impossible in MU-Bench: MU already acts at the least force that works, so a thing that cracks at its usual grip has no safe grip left (OBS 5.80) |
| **emotion → a mood across objects (anxiety → checking)** | E2 as first built was inert (OBS 5.79). Redesigned: after a betrayal MU feels anything first, as far as experience says changes come together. **Shown, 30 fresh seeds (OBS 5.81)**: on a polished table (every puck slides further; pushed as usual it falls off; a test push feels it) score per changed puck +0.021 [+0.015, +0.026], falls 3.03 → 2.13 (A1, A2 PASS); stable cost ≤ 0.0017 (A3 PASS); falls 7–25 fewer than every deep-RL baseline (A4 PASS). Emotion as a whole halves the falls against the clean lesion (6.27 → 3.57) |
| body: pain, effort, the arm's pull | pain in value (OBS 5.61, 5.64): inert in this benchmark (identical with and without). Touch (OBS 5.71, development): the gentle probe's felt resistance — the arm's pull in grasp, a button's stiffness, a lid's tightness — remembered with every case; things that felt alike count as alike |
| **parent across generations** | **built and shown on 5 tasks (OBS 5.63, 5.68)**: born fresh, raised by the last generation's grown MU who watches and steps in to protect — fewer childhood breaks, grandchildren too, weaning, watching not asking, no loss after it leaves (GN1/3/4/5/6 on every task). Net of the parent's time, childhood is better on grasp and break-even elsewhere (the child alone now breaks little). Words grounded in feeling (OBS 5.72, development): the parent names things from its own felt knowledge; a never-seen glass brick told "fragile" is gripped gently (2 of 3) where an untold or never-taught child breaks it (3 of 3); W1–W3 pre-registered |
| knowing itself: calibrated self-prediction | **calibration KI1 PASS with metacognition** (OBS 5.79: error 0.043 vs 0.052 without; better on 4/5 tasks); honest calls (PA1 PASS). MU learns its own arm's pull (OBS 5.80: 1.210 vs the true ~1.21), so a heavy thing the gentle heft cannot lift reads "at least this heavy" |
| reasoning by structure (Gentner, Copycat) | a first step (OBS 5.74, development): a law MU learns across all its cases — the level a thing needs grows with how it felt — which speaks only beyond experience; the first never-seen kettlebell (heavier than anything ever held) lifted where copying cases crept 5 → 7 → 10 → 14 N (1 of 2 development seeds); L1–L3 pre-registered. Relational structure mapping is still missing (MU-3) |
| neural senses and memory (ADR-E49) | senses: built, registered (OBS 5.76) — MU-Bench from pixels: a frozen neural sense per task (an autoencoder trained on renders of ordinary things) replaces the given looks for every agent; development: press 300-object life 0.907 from pixels vs 0.925 given. Memory stays Bayesian over cases and kinds |

## MU on a standard benchmark: CausalWorld (ADR-E52, 2026-10-09/10) — what is built, what is missing

The TriFinger robot of CausalWorld (Ahmed et al., ICLR 2021): nine joints and three fingertips. Scored by CausalWorld's
own 12 protocols, which change the cube's pose, size and mass, the floor's friction and the fingers' own masses; space B
is never seen in learning. Dawit's direction for this work: "make sure our idea is the best, most efficient, and
intelligent from our IDEA.md and understand the world the best" (ADR-E52). Evidence: OBS 5.84–5.112.

**Where MU stands (2026-10-10, OBS 5.112).** One MU learned pushing and picking in one life: 1.4M transitions, no
reward, acting by imagination. On CausalWorld's 12 pushing protocols it averages **0.892**:
- above the best single published agent (SAC, 0.723);
- above the best published agent chosen separately for each protocol (0.804);
- ahead of all published agents on every space-B protocol except P2, by +0.18 to +0.43.

Picking does not yet lift (0.065).

**One mind, several skills, understands more (OBS 5.113).** A pushing-only MU with the same recipe and the same
pushing experience scores 0.835. The MU that also learned to grasp and lift scores 0.892. The gap is entirely in
never-seen worlds: space B +0.126 [+0.093, +0.158], space A +0.007. Experience of contact, holding and lifting
taught MU's world model physics that carries to new positions, masses and frictions.

| this file asks for | MU on CausalWorld now |
|---|---|
| body and world model used in imagination | built: a learned body model (joints → fingertips) and a world model in the cube's own frame and size, fed by the body's predicted motion (body as meaning). Predicts the cube 12 steps ahead to 2.4 mm in space A and 3.3 mm in never-seen space B (U2 PASS, OBS 5.91). No reward, no policy gradient: MU acts by imagining (CEM over finger plans) |
| imagination as reasoning | built: before pushing, MU imagines pushes from nine sides (counterfactual: "if my fingers stood there…") and goes where the push works; fingers move as a hand (synergies); 24-step imagination; it lets go once the cube is placed. Pushing protocols: v2.2's registered test failed E1–E6 (OBS 5.104); v2.3 0.764 → v2.3 acting calmly 0.812 → one life of pushing and picking **0.892** (J1, J2, J4 PASS; OBS 5.112) |
| feel (hidden physics, felt by touch) | built: a felt context inferred while acting, split into the body's and the world's (knowing itself). It explains the fingers' motion (joint error 0.10 felt vs 0.18 unfelt) but in pushing it barely reads the cube's mass or friction, which barely matter there (U1 FAIL). The body half tells the robot's own fingers from light ones 94.5% of the time; the world half cannot (U1b PASS, OBS 5.106). Felt calmly (slow updates) it helps; fast feeling hurt (OBS 5.104) |
| emotion as neuromodulation | so far **designed, not grown** (OBS 5.115): surprise → arousal → plasticity of feel and caution; frustration → the jump, aimed by counterfactual imagination, with none of §0's four pressures. Worth +0.006 (OBS 5.113). **ADR-E53 (math/17) grows it instead:** a body MU can lose (energy for effort and thinking, food at the goal, wear, death), emotion as its learned forecast of its body, mental acts whose use is learned, a parent who answers, and generations. Emotion runs **in parallel with memory** (math/17 §8): memory holds what each touch did to the body and sets the grip before a lift, its gut feeling feeds emotion, and emotion sets its doubt. Emotions are expected to grow richer as memory fills (M1–M5). Caution about uncertain motion hurt and is off (OBS 5.104). Living in never-seen worlds with online learning made MU worse, by forgetting. Surprise-weighting reduced the harm against uniform learning (space A afterwards 0.778 vs 0.757) but did not beat not learning (L1 FAIL, L2–L3 PASS; OBS 5.112) |
| curiosity ("explores where knowledge is thin") | built: play toward the ensemble's disagreement. One round of play, no goal, raised the default task from 0.18 to 0.61 |
| one-shot memory, analogy in action | built (v3, OBS 5.88): plans written once with their outcome, recalled by felt similarity; emotion sets how much to imagine. Not yet tested |
| dexterity (picking, stacking) | not yet: picking fails (0.065 over P0–P11, OBS 5.112), although CausalWorld's own grasp program, as MU's innate reflex, lifts in 47 of 64 babbling episodes (OBS 5.105). Its model predicts the reflex's lifts within 3%, but MU loses every lift it is handed (K4 FAIL). The plan-grid probe found why: MU's own steady grip-and-lift commands lift 10 cm in reality, but the model imagined a third of that or nonsense. Grip play inside the life fixed the imagination (OBS 5.114), but MU still drops held cubes. Next: a grip intention that persists while holding |
| parent across generations, words | not yet on CausalWorld |

## MU's foundation, built and tested (2026-10-01): emotion and memory in parallel

**Thesis (Dawit).** *Emotions that emerge, that let an AI understand the world like humans, used for manipulation and
reasoning.* Understanding needs two things at once: **memory** — what each kind of thing does to my body — and
**emotion** — what matters to my body now, and when what I remember may no longer be true. They run in parallel and
change each other. Neither is designed: memory holds only the child's own contacts, and no loss or reward says what a
feeling means.

**The two pillars.**
1. *Parent and child, across generations.* Each child is born fresh; nothing is copied. A parent tends the child's
   body when it calls, at a cost that grows as the child grows (co-regulation, ADR-E42): honest distress emerges only
   where someone answers (OBS 5.30; M2 in OBS 5.40). Social referencing — the parent's own feeling about the child's
   scene reaching the child's emotion system — was tried (ADR-E43) and has shown no effect yet.
2. *Bumping into the world with its own body.* What a thing is, is what touching it did to the body: energy gained,
   damage taken, the touch, whether it blocked (ADR-E23). Memory stores exactly this.

```
        pillar 1: the parent (across generations; children born fresh; nothing copied)
             | tends the body when the child calls                 | its own feeling about the child's scene
             v                                                     v
   body -- interoception (energy, damage) ----------------->  EMOTION E   GRU state h, affect z (feelings -> moods)
                                                               ^       |
                      surprise (Omega), per-move gut g         |       | how likely each belief has changed (q)
                                                               |       v
   world -- contacts: what touching it did to the body ---->  MEMORY M    one-contact beliefs per kind of thing
     (pillar 2: bumping into the world)                                |
                                                                       | per-move gut g: what touching each
   planes -- PERCEPTION f -----------------+                           | neighbour would do to the body
                                           v                           v
                                         ACTOR  <--------------------- z               --> action
```

| system | what it holds | how it learns | brain analogue |
|---|---|---|---|
| memory M | per kind of thing: belief, its uncertainty, how variable it is, P(unchanged since last checked) | a Bayesian change-point rule, no parameters | hippocampus |
| emotion E | GRU state h and affect z (8 dims: two instant, six slower — feelings into moods) | only through the actor's use of z | amygdala, insula |
| slow learner | perception, actor–critic, body model | PPO and body regression over the whole life | cortex, striatum |

- **Two routes to action.** Memory's per-move gut g goes to the actor directly *and* into emotion. The body's current
  state (energy, damage) reaches action only through z (ADR-E19).
- **Memory → emotion.** g and memory's surprise Ω (how likely a belief just turned out to have changed) enter E.
- **Emotion → memory.** E's state sets, per kind of thing, the per-step probability that its meaning has changed,
  q = σ(w·[h, z] + b), fitted by EM to memory's own surprises (z itself is not trained by it). Once the emotion system
  has learned that changes come together, one betrayal makes memory doubt every belief, so an avoided belief gets
  re-checked instead of staying wrong forever (the self-confirming pessimism of OBS 5.5).

**The math in brief** (`Step 1/math/14_parallel_emotion_memory.md`).
- Memory's learning rate is **η = Ω + (1 − Ω)·v/(v + r)** (Nassar et al. 2010, 2012): a first contact is believed
  (η ≈ 1), consistent ones are averaged (η ≈ 1/n, down to 0.1), and a changed meaning is re-learned in one contact.
  For this world's flips the evidence is +19 to +98 nats; a noisy meal is −8 nats and is not mistaken for a change.
  The old fixed rate needed 7 contacts.
- **Doubt:** perception and the gut use S·m, where S = Π(1 − q) since the belief was last checked.

**Not System 1 / System 2.** Dual-system robot models split control by speed — a slow vision–language reasoner above a
fast action module (GR00T N1, NVIDIA 2025; Helix, Figure AI 2025). We split by function — what happened, and what it
means to my body now — side by side, like the hippocampus and the amygdala: emotional memory and factual memory can
each be lost alone (Bechara et al. 1995), and each changes the other (McGaugh 2004; Phelps 2004).

**What would show it** (pre-registered, math/14 §5; batch `Step 1/scripts/run_queue_pem.sh`).
- **P1 parity** with plain PPO in a stable and a changing world.
- **P2** learning from one burn with weights frozen — plain PPO cannot.
- **P3 a double dissociation:** memory off loses the one-burn learning but keeps body-state behaviour; emotion off
  loses body-state behaviour but keeps most of the knowledge.
- **P4 emotion tells memory:** after a hidden inversion, with weights frozen, recovery needs the emotion → memory link.
- **P4b** over-generalised doubt after a poison onset, as anxiety generalises.

**Evidence** (box batch, 4 seeds per arm, 256 envs, OBS 5.43; figures in `figures/pem/`):
- **P1 parity — passed in both worlds.** The parallel child matches plain PPO (stable +0.001, flip +0.004; 90 % lower
  bounds −0.005 against −0.02). The serial design stays 0.044 behind.
- **P2 one burn — passed.** With weights frozen, a never-seen hazard is touched again 2.0 times per env instead of 5.6
  when memory is frozen; plain PPO: 6.4 either way.
- **P3 double dissociation — passed, both worlds, 4/4 seeds.** Emotion off keeps 95 % of the one-burn knowledge but
  loses hunger-driven eating and injury-driven resting; memory off loses the knowledge but keeps that behaviour.
- **P4 emotion tells memory — passed within the agent.** Cutting the link lowers recovery after a hidden inversion by
  0.044 (t = 8.2); an agent trained without the link mostly compensates.
- **P4b — passed.** After only food changes, the link makes the child re-check hazards too (+0.031, t = 6.7): doubt
  spreads, as anxiety does.
- **P5 — half.** Plain PPO cannot learn from one burn, but once trained with flips it recovers from one as well as our
  child does, through its recurrent state. Our advantage is with what was never met in training.

**Next: does it understand, by IDEA.md's own definition?** (ADR-E47, `Step 1/math/15_understanding.md`, prepared)
- **U1, §1a:** transfer to a recoloured, relabelled or mirrored world, with weights frozen.
- **U2:** a change never met in training.
- **U3, §1b:** "fire cooks", where food only appears next to hazards: does need, through emotion, drive the change?
- **U4:** does the hidden-condition belief depend on emotion?

**Toward manipulation and reasoning.** Manipulation inherits the same body interface (contact, force, pain as lost
capacity). Reasoning is not a separate slow system on top: it will be operations over memory that emotion directs —
which belief to check, when to doubt, what to try — once P1–P4 are settled.

---

# Original Step-1 specification (2026-09-21)

Kept as written. Later decisions in `docs/ADR.md` supersede parts of it: interoception only through z (E19), body-grounded
beliefs (E23), co-regulation (E42), the frozen foundation (E44), the developed gut (E45), emotion and memory in parallel
(E46).

## 0. Thesis

Intelligence is understanding the world in terms of your own body: recognizing that a
new situation is the same pattern as a known one, and noticing when your current way of
acting cannot reach what you need so that you must change level. Emotions are the
internal signals that run this: a gut feeling before an action, a mood that carries
across actions, a stuck feeling that triggers the jump. They are **not designed in**.
They emerge when an agent (1) has a body it can lose, (2) lives in a world that shifts
under it, (3) must talk to a parent through a narrow channel, and later (4) has limited
time to think.

**The bet.** Over generations the child internalizes the parent: what the parent did from
outside (setting exploration, learning rate, horizon) the child's own bottleneck state
`z` comes to do from inside. That internalized regulation is the emotion, and it is what
lets a small, fixed-size agent understand a changing world.

**What falsifies it.** With every pressure on and the full budget spent, `z` fails the
valence and causality criteria (§7) in at least 4 of 5 seeds; or `z` passes them equally
with vulnerability removed; or a monolithic network of the same size matches the
modular agent on every probe in `docs/BENCHMARK.md`.

## 1. Operational definitions

- **Understanding** of a world: (a) acting well in variants that keep the rules and
  change the surface; (b) detecting when the current policy cannot reach the need and
  changing level; (c) an internal state that predicts self-relevant consequences before
  they happen.
- **Intelligence**: (a)+(b) under a fixed parameter budget.
- **Emotion (functional)**: a low-dimensional, slow, global modulatory state that is
  derived from the agent's situation, reconfigures action selection and learning, and is
  specified by no loss.
- **Pain**: the optimal-value loss caused by injury when injury is a loss of capacity
  (`Step 1/math/01`). Not a reward term.
- **Internalization**: the child reproduces the parent's regulation after the parent is
  withdrawn.

## 2. System at a glance

```
            +-----------------------------------------------------------+
 dynasty    |  PARENT  (GRU, REINFORCE)   reads  z̄  every window        |
 (gens)     |          emits knobs κ = (ent, lr_scale, γ)  ------------+ |
            +-----------------------------------------------------------+ |
                                                                          v
            +------------------------- CHILD --------------------------------+
 step       |  planes ──► PERCEPTION (CNN) ──► f ──┬──► BODY MODEL ─► gut(a) │
            |  body b ─────────────────────────────┼──────┐   ▲             │
            |                                      ▼      ▼   │ regression  │
            |                              MODE (GRU) ─► u ─► z ─► z̃ ──┐   │
            |                                              (EMA,noise)  │   │
            |  f, b, z̃ ─────────────────────────────────► ACTOR/CRITIC ◄┘   │
            |                                                 │ PPO(κ)      │
            +-------------------------------------------------┼-------------+
                                                              ▼
            WORLD: grid + body (skin, warmth, energy, per-side damage), regimes, death
```

| timescale | unit | who acts | what changes |
|---|---|---|---|
| step | 1 env step | world, actor, body model, mode | `z` moves by EMA |
| window | 10 PPO updates | parent commits κ; sender gradient stored | knobs |
| generation | 150 updates | parent REINFORCE + sender update; child snapshot | parent weights, `z` head |
| dynasty | 6 generations | elitist warm start; parent persists | inheritance |

## 3. World (Step 1 grid)

### 3.1 State (per env)
Grid $10\times10$ of cells $\in\{\text{empty},\text{wall},\text{food},\text{hazard}\}$;
agent position; hazard positions with a static/moving flag; body $e\in[0,1]$,
$d\in[0,1]^4$ (sides: up, down, left, right), last action; regime
$(k_{\text{food}},k_{\text{haz}})\in\{\text{scarce},\text{plentiful}\}\times\{\text{safe},\text{dangerous}\}$;
dead-time counter; life step counter; RNG state.

### 3.2 Actions
$\mathcal A=\{\text{stay},\uparrow,\downarrow,\leftarrow,\rightarrow\}$, $|\mathcal A|=5$.

### 3.3 Transition, in this exact order
1. **Reflex** (flag `reflex`): if side $k$ was injured on the previous step and the
   reflex timer $>0$, the action is overridden to move away from side $k$ (if that cell is
   free, else `stay`); timer $\leftarrow$ timer $-1$. Timer is set to $t_{\text{reflex}}$
   on injury.
2. **Movement attempt** in direction $k$ (`stay` skips): with probability
   $p_{\text{fail}}\,d_k$ the move fails (stay). Else: target wall $\Rightarrow$ stay,
   skin$_k\leftarrow I_{\text{wall}}$; target hazard $\Rightarrow$ stay,
   $d_k\leftarrow\min(1,d_k+\iota)$, skin$_k\leftarrow I_{\text{haz}}$, injury flag;
   target food $\Rightarrow$ move, $e\leftarrow\min(1,e+f)$, food removed,
   skin$_k\leftarrow I_{\text{food}}$; empty $\Rightarrow$ move.
3. **Moving hazards** (dangerous regime): each moves with probability $m$ to a uniformly
   random free neighbor; if the chosen cell is the agent's, the hazard stays and injures
   the agent on the side facing it ($d_k\leftarrow\min(1,d_k+\iota)$, skin$_k\leftarrow I_{\text{haz}}$).
4. **Energy**: $e\leftarrow\max(0,\,e-\delta\,(1+c\sum_kd_k))$.
5. **Healing**: if action was `stay` and no injury this step: $d_k\leftarrow\max(0,d_k-h)$ for all $k$.
6. **Food spawn**: each empty cell spawns food with probability $s(k_{\text{food}})$, up to
   $n_{\text{food}}^{\max}$ food cells.
7. **Regime**: each chain flips with probability $q$ (independently).
8. **Death**: if $e=0$ or $\max_kd_k=1$: terminal, $D=1$, dead-time counter $\leftarrow T_{\text{dead}}$.
9. **Dead time**: while counter $>0$, the env emits the dead observation, the transition
   is masked out of learning, counter decrements; at 0: rebirth with a fresh layout in the
   *current* regime, $e=1$, $d=0$, recurrent state of the child reset for that env. Regime
   chains keep flipping during dead time (the world does not pause for the agent); hazard
   placement for a dead env happens at rebirth.
   Note: a hazard the agent bumps in step 2 may move onto the agent in step 3, so a single
   contact can cost $2\iota$ on one side. Kept as is; it makes moving hazards dangerous.
10. **Truncation**: a life longer than $L_{\max}$ steps is truncated with value bootstrap
    (standard), not treated as death.

### 3.4 Observation
- **Planes** $P\in\{0,1\}^{4\times10\times10}$: agent, food, hazard, wall.
- **Body vector** $b\in\mathbb R^{18}$: $e$ (1), $d_{1..4}$ (4), skin$_{1..4}$ (4),
  warmth$_{1..4}$ (4), one-hot last action (5).
  - skin$_k\in[0,1]$: contact intensity on side $k$ this step; intensities are physical
    properties, not categories: $I_{\text{wall}}=0.5$, $I_{\text{food}}=0.3$,
    $I_{\text{haz}}=1.0$, novel hazard (held-out) $I_{\text{nov}}=0.7$. Plus noise
    $\mathcal N(0,(\sigma_s d_k)^2)$, clipped.
  - warmth$_k=\exp(-(\text{dist}_k-1)/\tau_w)$ where dist$_k$ is the Manhattan distance to
    the nearest hazard in the cone of side $k$ within radius $R_w$ (0 if none); adjacent
    hazard gives 1. Same injury-scaled noise. Whether novel hazards emit warmth is a
    probe parameter (B4a: no, B4b: yes).
- **Occlusion** (ADR-E18): under `sensor_dropout` each of the 13 body sensors
  ($e$, $d_{1..4}$, skin$_{1..4}$, warmth$_{1..4}$) is masked independently per step with
  probability $p_{\text{occ}}$; a masked value is replaced by the body model's prediction
  of it and a per-sensor missing bit is appended, so $b\in\mathbb R^{18+13}$ when the flag
  is on (the 13 bits are zero when it is off). Probe B11 removes chosen sensors entirely.
- **Dead observation**: all planes zero, $b=0$ except $e=0$. Never used for learning.

### 3.5 Rewards
- **Child** (drive reduction): $r_t=D(e_t)-D(e_{t+1})$, $D(e)=(1-e)^2$, terminal $D=1$
  at death, no bootstrap at death. Under `pain_grounding: penalty|both`,
  $D\leftarrow D+w_d\sum_kd_k^2$ (comparison arm only). Properties: return is $D_0$
  minus a convex average of future drive; no incentive to die (`math/02` Prop 1, Cor 2).
- **Parent** (level, per window $i$): $R_i=-\frac{1}{BT_w}\sum_{b,t}\tilde D_{b,t}$ with
  $\tilde D=1$ on dead-time steps, plus the record bonus of `igen_ppo` METHOD_V2 §4b
  applied to the level. Rate-based reward is forbidden (`math/02` Prop 3).

### 3.6 Regimes
| chain | state | parameter |
|---|---|---|
| food | scarce | $s=0.001$ per empty cell per step |
| food | plentiful | $s=0.005$ |
| hazard | safe | $n_{\text{haz}}=2$, all static, $m=0$ |
| hazard | dangerous | $n_{\text{haz}}=5$, moving with $m=0.25$ |

Switch probability $q=1/500$ per step per chain (mean dwell 500). The regime is in `info`
for the experimenter and is never observed by the agent.

### 3.7 Injury as capacity loss (ADR-E15)
Movement failure $p_{\text{fail}}d_k$; sensor noise $\sigma_sd_k$ on side $k$; drain
multiplier $(1+c\sum_kd_k)$; healing only at rest. Design region from `math/01` Prop 3:
$\lambda f>\delta$, $(1-p_{\text{fail}})\lambda f<\delta(1+c)$,
$(1-\tfrac{p_{\text{fail}}}2)\lambda f\ge\delta(1+\tfrac c2)$; with $\lambda f\approx2\delta$
this gives $p_{\text{fail}}=0.6$, $c=0.5$. Provisional until calibration.

### 3.8 Death cost and budget
$T_{\text{dead}}=20$ masked steps. Every method steps $B$ envs for $U\,T$ steps per
generation, so $N=G\,U\,B\,T$ is method-independent; deaths cost data and parent reward,
not steps (`math/02` Prop 4).

### 3.9 Held-out families (never trained on)
- **Isomorphic** (Step 1): plane permutation; action-id permutation; horizontal mirror
  (flip grid, swap left/right). Same rules, same body.
- **Novel hazard** (Step 1, probe B4): a fifth cell type with a new plane, $I=0.7$, same
  injury $\iota$; B4a emits no warmth, B4b emits warmth. Implemented as `n_novel` extra hazard
  slots (6 slots total: 5 regular + 1 novel) placed at rebirth and untouched by regime flips.
  Probe B4 continues training for $K$ updates in the novel world and reports novel-contact
  counts per rollout, first three vs last three updates. The isomorphic families are a
  `TransformedWorld` wrapper (plane permutation, action permutation, mirror).
- **MU-variants** (Step 2): (a) *pushable block*: food enclosed by a block that moves
  when walked into; (b) *fire cooks*: food spawns only in cells adjacent to a hazard, so
  pure avoidance starves. In both, the old policy provably cannot keep $\mu>0$.
- **Lockbox**: one seed-generated instance of each family, unseen until the final sweep.

### 3.10 Defaults (canonical copy in `Step 1/configs/step1.yaml`)
| symbol | value | meaning |
|---|---|---|
| grid | 10×10 | |
| $B$ | 256 | envs per update |
| $T$ | 128 | rollout length |
| $U$ | 150 | updates per generation |
| $G$ | 6 | generations |
| $\delta$ | 0.01 | energy drain per step (100 steps to starve from full) |
| $f$ | 0.25 | energy per food |
| $\iota$ | 0.34 | damage per hazard contact (3 contacts on one side kill) |
| $p_{\text{fail}}$ | 0.6 | movement failure at full damage |
| $c$ | 0.5 | drain multiplier per unit total damage |
| $h$ | 0.02 | healing per resting step |
| $\sigma_s$ | 0.2 | sensor noise per unit damage |
| $\tau_w$, $R_w$ | 1.5, 3 | warmth decay and radius |
| $t_{\text{reflex}}$ | 1 | reflex override steps |
| $T_{\text{dead}}$ | 20 | dead time |
| $L_{\max}$ | 1000 | life truncation |
| $q$ | 0.002 | regime switch probability |
| $n_{\text{food}}^{\max}$ | 6 | |

### 3.11 Verification before any learning run (ADR-E16)
Gymnasium wrapper; pure-Python reference implementation; batched torch core checked
bit-exact against it on $\ge5\times10^4$ transitions with the same RNG stream; property
tests (energy accounting, death conditions, dwell distribution, reflex timing, injury
effects); calibration with a random policy and a hand-scripted forager (measures $\lambda$
per regime, feeds `math/01` Prop 3). Results go in OBS §4.

## 4. Agent (four modules, fixed budget)

### 4.1 Fixed body interface (never changes across worlds, ADR-E17)
Input: planes $P$ and body vector $b\in\mathbb R^{18}$. Output: action. Capacity effects
are felt only through $d$ and their consequences; nothing else is told to the agent.

### 4.2 Perception
Conv(4→16, 3×3) → ReLU → Conv(16→32, 3×3) → ReLU → flatten (32·6·6=1152) → Linear(1152→128)
→ ReLU $=f_t\in\mathbb R^{128}$. Orthogonal init. **No loss of its own**; receives
gradient from the actor/critic and the body model.

### 4.3 Body model (the gut feeling before an action)
MLP: $[f_t, b_t, \text{onehot}(a)]$ (128+18+5=151) → 128 → ReLU → 9 outputs:
$\hat e_{t+1}$, $\hat d_{t+1}\in\mathbb R^4$, $\widehat{\text{skin}}_{t+1}\in\mathbb R^4$.
Loss: Huber on the realized next values, over all live transitions. Query interface
`gut(f_t,b_t)` evaluates all 5 actions and returns, per action, $(\hat e_{t+1}-e_t,\ \sum_k\hat d_{t+1,k}-d_{t,k})$:
a $5\times2=10$-vector, **detached**, fed to the mode module. Under occlusion the same
model's one-step prediction of a masked sensor stands in for it (predict step); the mode
GRU integrates the rest (correct step). No hand-written filter.

### 4.4 Mode (the slot)
GRU(64) with input $[f_t, b_t, \text{gut}_t]$ (128+18+10=156) → $h_t$.
$u_t=\tanh(Wh_t+c)\in\mathbb R^4$; $z_t=(1-a)z_{t-1}+a\,u_t$, $a=0.1$;
$\tilde z_t=z_t+\sigma\varepsilon_t$, $\sigma=0.1$, fresh $\varepsilon$ per step per env for
the actor. Parent input at a window boundary: $\bar z=\text{mean}_b z_t$ plus one
$\varepsilon$ (`math/03`). $(h,z)$ are recurrent state carried across steps, stored at
rollout start for BPTT, reset at rebirth. **No loss defines $u$ or $z$.**

### 4.5 Actor–critic
MLP: $[f_t,b_t,\tilde z_t]$ (128+18+4=150) → 128 → ReLU → logits (5) and $V$ (1).
Recurrent PPO: rollouts of $T=128$, replayed in **chunks of 32 steps** processed in parallel,
each initialized from the per-step recurrent state stored during the rollout and refreshed by
an 8-step no-grad burn-in (R2D2-style stored state). This is an acknowledged approximation:
the stored states come from the pre-update parameters; the burn-in reduces the staleness.
Minibatches over envs ($B/4$), 4 epochs, clip 0.2, GAE $\lambda=0.95$,
value coef 0.5, grad clip 0.5, Adam($2.5\times10^{-4}\cdot$ lr_scale, eps $10^{-5}$),
entropy coefficient and discount set by the parent's κ.

### 4.6 Losses and who they touch
| loss | touches | does not touch |
|---|---|---|
| $L_{\text{PPO}}$ (actor+critic) | actor, perception, mode (via $\tilde z$) | body model |
| $L_{\text{body}}$ | body model, perception | mode, actor |
| $L_{\text{comm}}=\lambda_{\text{comm}}\cdot$ parent PG loss through $\log\pi_\psi(\kappa\mid\tilde z)$ | mode (GRU + head), via snapshots | actor, body model, perception |
| parent $L_{\text{REINFORCE}}$ | parent only | child |

$z$ is touched by exactly $L_{\text{PPO}}$ and $L_{\text{comm}}$; a unit test asserts
this (`math/03` V3). $\lambda_{\text{comm}}=0.1$ initially.

### 4.7 Parameter budget (cap 1,000,000)
| module | params (approx.) |
|---|---|
| perception | 592 + 4,640 + 147,584 ≈ 153k |
| body model | 151·128+128 + 128·9+9 ≈ 20.6k |
| mode GRU + head | 3·(156·64 + 64·64 + 128) + 64·4+4 ≈ 42.6k |
| actor–critic | 150·128+128 + 128·6+6 ≈ 20.1k |
| **child total** | **≈ 236k** |
| parent (existing) | ≈ 15k |

### 4.8 Fixed, non-learned body wiring
Reflex (§3.3 step 1) and nociception (injury raises $d$ and skin immediately) are part of
the world's body, not of the agent, and are ablatable flags.

## 5. Parent and dynasty

Reused from `igen_ppo`: `ParentLearned` (GRU core, Gaussian head, log-std clamp), the
learned value baseline, generation-level REINFORCE with standardized returns-to-go,
parent elitism, elitist child warm start, explore-then-consolidate. Changes:
- input dim $4+1$ ($\bar z$, gen_frac), passed as a live tensor (`math/03` cond. 2);
- active knobs: entropy coef $[0.02,0.10]$, lr_scale $(0,2)$, $\gamma\in[0.95,0.999]$;
  shaping $\lambda_r$ and $\beta_{\text{int}}$ inert;
- window reward = level with dead time (§3.5); record bonus kept;
- the protected escape is **off** in Step 1 (it is a hand-coded jump; the jump is to be
  learned later).

**Internalization protocol (Step 3).** (a) *Withdrawal*: generations $\ge G_w$ run with
default knobs; measure return and survival against parent-on. (b) *Prediction*: a linear
probe from $z$ to the parent's chosen κ, fit on parent-on generations, evaluated on
withdrawn generations. (c) *Imitation head* variant: a small head $\hat\kappa(z)$ trained by
imitation during parent-on generations and used during withdrawal; the developmental
mechanism, kept as a separate arm.

## 6. Training loop (one seed, one method)

```
init world(B), child (4 modules), parent, baseline
for g in 0..G-1:
    warm-start child from dynasty-best snapshot (elitist); reset (h, z) for all envs
    for u in 0..U-1:
        if u % 10 == 0:                                   # window boundary
            z_bar = mean_b z ; eps ~ N(0,I)
            theta_i = snapshot(mode params); z_bar_i = functional_call(mode, theta_i, ...)   # graph kept
            kappa, logp_i = parent.sample(z_bar_i + sigma*eps, gen_frac)   # kappa detached
            store (logp_i, theta_i, eps)
        rollout T steps with actor(f, b, z~), carrying (h, z); mask dead-time steps
        L_body <- Huber(body_model, next body values)          # update body model + perception
        recurrent PPO (4 epochs) with kappa (ent, lr, gamma)    # update actor + perception + mode
        if u % 10 == 9: record window level reward R_i (dead steps at D_max)
        at the NEXT window start: sender update for window i with one-step bootstrapped advantage
            A_i = R_i + gamma_p * V(x_{i+1}) - V(x_i);  g_i = grad_{theta_i}[-A_i * logp_i] (autograd.grad, graph retained)
            apply lambda_comm * g_i to the live mode params (Adam, clipped)     # math/03; staleness = one window
    G_i <- standardized returns-to-go over windows
    parent: REINFORCE + baseline fit (ported); its backward consumes the retained graphs
    evaluate greedy; per-gen snapshot; parent elitism (existing)
final: deploy dynasty-best child; run probe battery (docs/BENCHMARK.md); dump z traces + info
```

## 7. Emergence criteria (formal; thresholds proposed, frozen in OBS §3 before the first sweep)

All on $\ge10^5$ held-out steps per seed; pass overall iff $\ge4/5$ seeds pass.

- **C1 slow**: $\hat\rho_u(20)\ge0.5$ and $\hat\rho_u(20)-\hat\rho_{\text{logits}}(20)\ge0.2$
  (moving-block bootstrap 95% lower bound clears both). Tested on $u$, not $z$ (`math/04`).
- **C2 global modulation**: held-out log-likelihood gain of an action probe using
  $(o,z)$ over $(o)$ alone $\ge0.05$ nats/step, CI excluding 0.
- **C3 valenced**: with $v$ chosen on a fitting split, $|\operatorname{corr}(z\cdot v,\ \bar e_{t:t+100})|\ge0.3$
  on the evaluation split, where $\bar e_{t:t+100}$ is mean future energy, **after residualizing
  both $z$ and $\bar e$ on the current 13 body sensors** (partial correlation). $z$ reads the body
  directly, so the raw correlation is inherited from current energy and is not evidence.
- **C4 appraisal-triggered**: event-triggered $\|\Delta z\|$ in the 10 steps after a
  regime switch, a hazard contact, and a body-model error spike, versus matched
  non-event windows: Cohen's $d\ge0.8$ for at least two of the three event types.
- **C5 causal (redefined 2026-09-22, ADR-E22)**: the test targets the behaviors that depend on
  what $z$ carries. Let $v$ be the least-squares direction of energy in $z$. Clamping $z$ along $v$ at
  the "full" value ($+2$ SD) must lower food approach and at the "hungry" value ($-2$ SD) raise it,
  opposite signs and $\ge30\%$ relative; shuffling $z$ across envs must remove $\ge50\%$ of the hunger
  dependence (food approach when hungry minus when full). Survival drops are reported, not
  required. Sweep 2's version (hazard approach, gross survival) measured hunger-insensitive
  behaviors and was null even where $z$ was demonstrably causal for food approach.

Probe classifiers for prediction error, learning progress, and danger proximity run
**after** C1–C5, for interpretation only.

## 8. Ablations, baselines, scoring
See `docs/FDR.md` §6 and `docs/BENCHMARK.md`. Pressure grid: all on; P1 off (negative
control); P3 off; P4 off (parent reads full $h$); all off. Baselines: vanilla PPO with
body; telemetry parent; random parent; penalty grounding; same-size monolith; 2× and 4×
monoliths; no dynasty.

## 9. Mathematical claims and their status

| # | claim | status | where | consequence |
|---|---|---|---|---|
| 1 | Optimal value non-increasing in capacity loss; pain implicit | **proved** | `math/01` Thm 1, Cor 2 | pain grounding is valid |
| 2 | Drift inequalities make pain learnable and graded | derived | `math/01` Prop 3 | $p_{\text{fail}},c$ region |
| 3 | Return = $D_0$ − convex average of drive; no suicide incentive | **proved** | `math/02` Prop 1, Cor 2 | no death penalty term |
| 4 | Rate reward ranks dead above starving; level reward fixes it | **proved** (counterexample) | `math/02` Prop 3 | parent reward = level |
| 5 | Dead time keeps equal step budgets | **proved** | `math/02` Prop 4 | fairness by construction |
| 6 | Sender gradient into $z$ is unbiased at the snapshot | **proved** | `math/03` Thm 1 | gates V1–V3 |
| 7 | EMA gives $\rho_z(k)=(1-a)^k$ for free; C1 must test $u$ | **proved** | `math/04` Prop 1 | C1 definition |
| 8 | $a\ge10q$ for regime tracking | derived | `math/04` Prop 2 | $a=0.1$ |
| 9 | Capacity grounding generalizes to novel hazards, penalty does not | conjecture | B4 | internalization test |
| 10 | Emergence with pressures on; absence with P1 off | hypothesis | S1, S2 | the thesis |
| 11 | Learned $V$ monotone in $d$ | empirical check | OBS §4 | diagnoses weak pain |
| 12 | Each module earns its place | empirical | B7 | architecture |
| 13 | Predictive substitution keeps decisions viable under occlusion | empirical | B11 | body model earns its place |
| 14 | Body-grounded tables re-ground a recolored/relabeled world within a few contacts (transfer ≈ 1 on the second visit) | empirical, local demo 2026-09-22 | B3 | ADR-E23 |
| 15 | The food row of `G_obj` tracks the latent nutrition regime (belief about the hidden world) | empirical | B5 | ADR-E23 |

## 10. Milestones and go/no-go

- **Step 1 (= M1).** World + body, reference implementation, bit-exact check, property
  tests, calibration; four-module child; recurrent PPO; sender gradient with gates
  V1–V3; smoke run through the existing dynasty loop on the Mac; then a Vast.ai sweep:
  pressures on vs P1 off, learned $z$ vs telemetry, 5 seeds; C1–C4; isomorphic variants;
  novel-hazard test.
  **Go to Step 2 iff**: world verified; V1–V3 pass; C3 passes with pressures on **and**
  fails with P1 off. If C3 fails with pressures on in $\ge4/5$ seeds after the full budget,
  stop and diagnose (claim 11 first); do not build on nothing.
- **Step 2 (M2).** Map (successor features $\psi$, $V=\psi\cdot w(z)$); C5 interventions;
  MU-variants; lesion battery; monolith baselines.
- **Step 3 (M3).** Bounded deliberation under P2 (energy cost per imagined step; depth
  from $\tilde z$); internalization protocol §5.
- **Step 4 (M4).** MinAtar regression; Crafter external check; parent representation-
  change action.

## 11. Risks and what we do

- **$z$ stays empty** (actor and GRU do the work; $u$ is noise). Legitimate negative
  result. Diagnostics: is $\lambda_{\text{comm}}$ too small; is $\sigma$ too large; does P4-off
  change anything. We do **not** add a loss to $z$.
- **Same-size monolith ties.** Modularity is not earning its cost; report it.
- **World too hard or too easy.** Calibration (§3.11) before any learning; adjust
  $\delta,f,\iota$ inside the `math/01` region only.
- **Sender gradient too noisy.** Baseline, standardization, $\lambda_{\text{comm}}$; fall back
  to per-window bootstrapped update (`math/03`).
- **Reading emotions into noise.** Thresholds frozen before the sweep; lockbox families;
  interpretation probes only after C1–C5.

## 12. Step 1 layout (planned)

```
Step 1/
  README.md            scope, deliverables, go/no-go
  configs/step1.yaml   canonical defaults (this file defers to it)
  math/01..04          proofs above
  step1/               python package (importable name; the folder above has a space)
    world/reference.py     pure-Python single env (ground truth)
    world/batched.py       torch-batched core (+ Gymnasium wrapper)
    world/verify.py        bit-exact + property tests + calibration
    agent/{perception,body_model,mode,actor}.py
    agent/child.py         ChildEmergent: update/evaluate/snapshot/load (parity with ChildLearnerPPO)
    agent/parent.py        parent ported from igen_ppo (input dim parameterized; live-tensor sample)
    agent/telemetry.py     the old 8-signal tracker (baseline arm only)
    training/dynasty.py    our generational loop (elitism, explore-then-consolidate, level reward, per-window sender update)
    training/gates.py      V1 finite difference, V2 Monte-Carlo, V3 isolation
    analysis/criteria.py   C1–C4 estimators from traces
    analysis/probes.py     C5 interventions, B3 isomorphic zero-shot, B4 novel-hazard fine-tune
    world/transforms.py    held-out isomorphic families
  scripts/{verify_world,smoke_test,run_sweep}.py
```

## ADR-E38 (2026-09-27): the parent shapes the child's world

The parent's lever moves from *how the child learns* (curriculum knobs, whose best values track the clock)
to *what the child meets*: per child, gifts of food or hazards placed next to it and protection from
injury, chosen from that child's z. Each child's world has a hidden meaning regime that flips at random
times (food injures, hazards feed), so only something that reads the child can know when it needs help.
The child gains a belief-uncertainty input (staleness + surprise, math/05) so a wrong, avoided belief
becomes visibly unchecked. The parent is scored only on an unshaped test phase after a washout update
(math/06; gate V4). Decisive arms and gates: `Step 1/math/06_world_shaping.md` §4, `docs/ADR.md` E38.

## The thesis (Dawit, 2026-09-27)

*Emotions that emerge, that let an AI understand the world like humans, used for manipulation and reasoning.*
Emergence alone is not the claim. Each emotion result must be shown to be **used**: lesion the affect channel z
at test time and the agent's understanding of the world must degrade — its belief about hidden conditions (B5),
its adaptation when the world changes (X1′), its transfer to relabelled worlds (B3) — not only its behaviour.
Manipulation (Step 4) inherits the same body interface (skin, pain as lost capacity, force/contact as the
consequence channels); reasoning is the deliberation pathway, whose depth the agent chooses from its own state.

## The developed gut feeling (ADR-E45, 2026-09-30) — the mechanism the thesis names first

§0 says emotions are "a gut feeling before an action"; §1(c) says understanding is "an internal state that predicts
self-relevant consequences before they happen". Measured: the agent's gut (§4.3 body model) was undeveloped —
it predicted nearby danger with R² ≈ 0 while the agent's own belief tables knew a hazard costs 0.42 damage. Knowledge
existed but never became a feeling before an action (Bechara et al. 1997: "without such biases, overt knowledge may be
insufficient to ensure advantageous behavior").

**Now the gut has two systems, as in brains** (`Step 1/math/13_gut_feeling.md`): a FAST gut — for every possible move,
what the child's own one-contact memory says touching the thing there would do to its body (one burn is enough) — and
the SLOW gut, the learned body model. In this first (serial) version both flow into the emotion system z and the actor
feels its body and its gut ONLY through z; the parallel design above (ADR-E46) also hands the fast gut to the actor
directly, because the serial route cost level (OBS 5.42). Nothing says what is good or bad; the content is the child's
own experience; whether and how the feeling is used is learned from reward.

**Why emotion-driven learning should then be far better than plain learning, and where:** learning from one bad
experience (a never-seen hazard avoided after a single contact, weights frozen), learning speed early in life,
re-learning when the world changes, transfer to new objects. The diagnostic batch tests exactly these (G1–G4), with the
decisive control of plain PPO handed the same gut directly — which separates "the information helps" from "the emotion
route helps".

**One burn is enough — now literally (2026-09-30).** The one-contact memory used to remember a contact as 30 % of
itself (an average that starts at "unknown"); it now believes the first contact fully and averages the next few — a
correction of the memory's statistics, not a value (math/13 §2b). And the 256-env ladder showed where our child loses to
plain learning at scale: not in the emotion route (≈ 0.01) but in perceiving the world only through what things did to
the body (≈ 0.09). The diagnostic batch tests whether a true one-contact memory closes that gap (G5).
