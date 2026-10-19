# math/18 — MU thinks: isomorphic thinking, felt memory and emotion for manipulation (MU-3; ADR-E55)

Dawit, 2026-10-17: *"we need to make robots think, so any manipulation is possible ... intelligence is formed through
isomorphic thinking, emotions, and memory — as in IDEA.md ... any fixes, evidenced by references — let's be extremely
smart and creative and innovative."* And: *"reviewers may ask, how do we measure it understands the world, it knows and
emotions help it navigate?"* IDEA.md's staging names this step: **MU-3, reasoning by structure** (and the parent's words).

## 0. Why now: what OBS 5.151–5.152 showed

What works:
- **MU predicts the physical world.** Its object world model predicts 78–96% of block motion in held-out play. Tasks it never saw are predicted as well as seen ones when they are structurally alike (pushing, picking, stacking2), and it shows infant-like surprise: a pushed block moving back toward the hand surprises it at 97% of moments.
- **It knows its body.** The learned hand explains 97–99% of how its fingertips depart from their commands, and it measured its own fingertip radius (10 mm) from contact.
- **Emotion pays.** Safe deviation from habit buys +0.055 [+0.035, +0.074] over fixed acts on pushing, confirmed on fresh worlds and better on all 12 protocols.

What fails:
- **The choice of action.** The general mind scores about 6,000 random fingertip trajectories a step: brute force in imagination.
- **Lifting.** It never discovered lifting. MU's own play contained almost no lifts (a block rose 5 cm in 0.9% of 1,280 play episodes), so towers, pick-and-place and general stay at the still hand's level.
- **The diagnosis.** Prediction is not the bottleneck. Thinking is.

**The brain's advantage is structure, not size.** The human brain has about 86 billion neurons (Herculano-Houzel 2009); what people lack is internet-scale data. People learn manipulation from a handful of experiences by:
- recognising the new as the same pattern as the known (analogy);
- remembering each experience at once;
- letting what is felt steer what is tried (Lake et al. 2017; Hofstadter & Sander 2013).

MU-3 builds those three, on top of the world and body models MU already has. It stays under 1M learned parameters, and its memory is episodes, not weights.

## 1. Thesis: thinking is analogy proposing, imagination testing, emotion steering, memory keeping

1. **Analogy proposes.** A new scene and goal recall felt episodes whose *structure* matches, not their surface. Their way of acting is mapped onto the present objects (Gentner 1983; Hofstadter & Mitchell 1995).
2. **Imagination tests.** Each mapped plan runs in the learned world and hand models, and its continuous details are refined locally. This is "sample, simulate, update", the loop with which people solve new physical problems in a few tries (Allen, Smith & Tenenbaum 2020; Battaglia, Hamrick & Tenenbaum 2013).
3. **Emotion steers.** It decides what matters now, how widely to search, and when to stop thinking and act, to change level (the MU jump), or to call the parent (Damasio 1994; Doya 2002; Aston-Jones & Cohen 2005).
4. **Memory keeps.** Every experience is written at once, as strongly as it was felt. What two experiences share becomes a concept of how to do things (McClelland et al. 1995; Gick & Holyoak 1983; Tse et al. 2007).

## 2. The machine

### 2.1 The structure of a scene (what analogy maps over)

Relations from core knowledge (Spelke & Kinzler 2007; Baillargeon 2004), computed from each object's box (size, position, orientation; `cw_objworld.box_sdf`) and the fingertips:
- contact(a, b): touching;
- supports(a, b): a below b, overlapping, in contact;
- held(x): two or more tips on opposing faces, x off the floor;
- blocked(x, goal): a fixed object between x and its goal;
- at(x, goal): x overlapping its goal box;
- beside, behind, above(a, b): relative to the direction x must travel.

Each has a soft strength in [0, 1]. A scene is a graph: objects, goals and the hand as nodes, relations as edges. Later, MU learns which relations matter and invents new ones (predicate invention: Silver et al. 2023; Konidaris, Kaelbling & Lozano-Pérez 2018).

### 2.2 The units of manipulation: action phases bounded by contact events

People manipulate as a sequence of action phases, each ending in a predicted sensory event: contact, lift-off, touch-down, release. The brain checks each event, and a mismatch triggers a correction within about 0.1 s (Johansson & Flanagan 2009; Flanagan, Bowman & Johansson 2006).

MU's innate part is only the event detectors (touch, lift-off, slip, release), from the fingertip forces CausalWorld already reports (`cw_server` "step_sense"), and the grasp reflex of play. **Phases are segmented from experience, not designed (ADR-E54).**

An episode is then a sentence of events, e.g. [touch, squeeze, lift-off, carry, touch-down, release]: a grammar of action (Pastra & Aloimonos 2012). The same sentence is picking, pick-and-place, stacking, and each level of a tower. That is what makes them isomorphic.

### 2.3 Felt episodic memory (the hippocampus)

Each episode is written once (complementary learning systems: McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis & McClelland 2016). For every phase it stores:
- the scene's relational graph at the start;
- the phase's parameters in the involved objects' own frames (which faces, how deep a squeeze, how high);
- the predicted and felt events;
- what the phase did to the body (effort, slip, force);
- the progress made toward the goal (the body's food);
- the emotion at the time.

**Write strength grows with arousal**: emotional experiences are consolidated more strongly (McGaugh 2004).

Retrieval is two-stage (MAC/FAC: Forbus, Gentner & Law 1995): a cheap content vector (which relations, which kinds of objects, which goal relations) picks candidates, and structure mapping (2.4) ranks them. This extends MU-2's felt case memory (IDEA.md: competent after about 25 objects where PPO needs about 2,000).

### 2.4 Isomorphic thinking: structure mapping with slippage

Mapping finds the one-to-one correspondence between the present scene's objects and goals and a recalled episode's that preserves the most relations (structure-mapping engine: Falkenhainer, Forbus & Gentner 1989):
- it prefers systems of relations ("lifting x made x at its goal") over single matches (systematicity: Gentner 1983);
- related concepts may slip at a cost (Copycat's slipnet: Hofstadter & Mitchell 1995; Mitchell 1993): left↔right, behind↔beside, push↔pull, block↔wall.

The mapped episode's phase sentence, with its roles filled by the present objects, is a **candidate plan**. When memory is empty, the candidates are the reflexes and play.

### 2.5 Imagination: sample, simulate, update

Every candidate is simulated in the world model and the learned hand model (`cw_objworld.ObjectWorld`, `HandWorld`), phase by phase, with its predicted events. Continuous details (exact contact points, squeeze depth, lift height) are refined around the analog's values with a small local search: tens of samples per candidate, about ten candidates, against about 6,000 blind trajectories now.

After a real attempt, what was felt updates memory at once (Allen et al. 2020: people's few-try learning on new physical problems is matched by exactly this loop with object-based priors).

### 2.6 Choosing by feeling

- **Before imagining:** each candidate already carries a gut feeling, the felt valence of its analogs. Bad memories prune candidates before deliberation (somatic markers: Damasio 1994; Bechara, Damasio, Tranel & Damasio 1997).
- **After imagining:** a candidate's worth is
  - imagined progress (the body's food),
  - plus the gut feeling,
  - minus effort,
  - weighted by what the body needs now (IDEA.md: value from the body).
- **Confidence** comes from agreement between imagination and memory, and among the world model's members. It decides whether to act, think more, practise, or call the parent (metacognition: Fleming & Daw 2017).
- **Departure from the habitual plan only on sure evidence** (safe improvement, κ 2; OBS 5.152).

### 2.7 Acting by events: anticipation and correction

Each phase runs closed-loop toward its predicted event, with its parameters set in advance from memory. The squeeze for a kind of object comes from how heavy and slippery that kind felt, as people set grip force before lift-off from memory of the object (Johansson & Westling 1984; Johansson & Flanagan 2009). A mismatch at an event (no contact yet, a slip, no lift-off) triggers:
- a fast correction: squeeze harder, reach again;
- surprise, which raises arousal, strengthens the memory write and revises the plan.

This addresses OBS 5.112–5.114, where MU lost every lift it was handed: it had no persistent grip and no slip correction.

### 2.8 Emotion as the temperature of thought

In Copycat, temperature sets how loosely concepts are mapped. It rises when the current structure is poor and falls as a good one forms, so the program explores when stuck and focuses when right (Hofstadter & Mitchell 1995). The brain's locus coeruleus–norepinephrine system does the same for behaviour: tonic release when payoff falls drives disengagement and exploration (adaptive gain: Aston-Jones & Cohen 2005). Neuromodulators set exploration, learning rate and horizon more generally (Doya 2002; Yu & Dayan 2005).

MU-3 joins them:
- **Frustration** (progress below what was expected over a window) raises temperature: retrieval reaches further, slippage gets cheaper, parameters get bolder. Success cools it.
- **Extreme frustration is the MU jump:** reframe the goal (another decomposition), switch the kind of movement, or call the parent.
- **Surprise** raises arousal, and arousal sets learning rate and memory strength (Behrens et al. 2007; Nassar et al. 2010).
- **Curiosity** (learning progress) chooses what to practise in play (Oudeyer, Kaplan & Hafner 2007; Gottlieb & Oudeyer 2018).

**Creativity becomes a measurable function of emotion (E2 below).**

**Grown, not designed (ADR-E57, 2026-10-19).** The frustration timer above is MU-3's habit. On top of it, MU v4's emotion chooses six mental acts every 10 steps (`cw_mind3`):
- how widely and how far to think;
- how boldly to act;
- how strongly to write what is felt;
- whether to keep at the plan;
- whether to call the parent;
- whether to let go and think again.
The feeling that chooses them is a recurrent system trained only to forecast MU's body (energy, wear, death). It is grown in MU-3's own life, and leaves the habit only on sure evidence (κ 2).

### 2.9 Concepts of how to do things: schemas induced by comparison

When an episode succeeds with a plan mapped from an analog, the two are compared. What they share (the relational skeleton, the phase sentence, the range of parameters that worked) becomes an abstract **schema** with roles ("x onto y"). Comparing two cases is how people form transferable schemas: one case rarely transfers, two compared do (Gick & Holyoak 1983; Gentner, Loewenstein & Thompson 2003). Relational concepts can be discovered this way from unstructured examples (DORA: Doumas, Hummel & Sandhofer 2008); libraries of abstractions grow from solved problems (DreamCoder: Ellis et al. 2021).

Schemas are retrieved first. With a schema in hand, a new instance is learned in one trial, as rats with a spatial schema learn new paired associates in one trial (Tse et al. 2007). **IDEA.md's "small vocabulary of movements with parameters" is grown this way, not designed.**

### 2.10 Sleep: replay where it matters

Between lives, episodes are replayed to retrain the world and hand models. Priority is surprise times usefulness to future plans (prioritized memory access: Mattar & Daw 2018; hippocampal replay in sleep: Wilson & McNaughton 1994), with emotional episodes first (McGaugh 2004). The slow learners improve exactly where predictions failed in situations that matter.

### 2.11 The parent, and any robot: isomorphism of events

A parent's demonstration is an episode in the parent's body. The child maps it onto its own body at the level of the event sentence (which face touched, then lift-off, then touch-down), not joint angles. This is the "like me" mapping by which infants learn from others (Meltzoff 2007; natural pedagogy: Csibra & Gergely 2009).

The same mapping carries a skill **across robots**: the event sentence is body-free, and each robot's learned hand model executes it (TriFinger in CausalWorld, a Sawyer gripper in Meta-World, a Franka in ManiSkill).

### 2.12 Symmetry as built-in isomorphism

Physics does not change when a scene is rotated about gravity or shifted. A world model built to respect that learns a push from one side for every side (geometric deep learning: Bronstein et al. 2021; equivariant RL: Wang, Walters & Platt 2022; few-shot manipulation from equivariant object representations: Simeonov et al. 2022). MU's object model is already translation-free and order-free; MU-3 computes each pair's message in the pair's own frame about gravity.

### 2.13 Size

| part | learned parameters |
|---|---|
| world model | ≈ 0.2M |
| hand model | ≈ 0.1M |
| emotion | ≈ 0.05M |
| retrieval embedding | ≈ 0.05M |
| **total** | **< 1M**; memory is episodes |

For comparison: TD-MPC2 5M–317M, DreamerV3 12M and up, vision-language-action models billions.

## 3. What reviewers will ask, and how each claim is shown

Each claim has a test that could fail, a control, and a threshold frozen before data (IDEA.md §1 and §7; Lake et al. 2017's criteria: intuitive physics, causality, compositionality, learning to learn).

### 3.1 Does it understand the world?

- **U5 prediction across isomorphic tasks.** Each task held out of the world model's training: the unseen task's motion explained, against seen.
  - Done (OBS 5.152): pushing 78% unseen vs 78% seen; picking 85 vs 86; stacking2 84 vs 86.
  - Honestly bounded: it fails on a kind of object never met (the wall) and on very different arrangements (towers, creative).
- **U6 counterfactuals** (Pearl's third rung: Pearl 2009).
  - Reset the simulator to the same state, execute an action MU did not take, compare with what MU imagined.
  - Threshold: counterfactual error ≤ 1.5× factual error. A model-free agent cannot answer at all.
- **U7 violation of expectation across core concepts** (infant paradigm: Spelke & Kinzler 2007; machine version: Piloto et al. 2022; IntPhys: Riochet et al. 2022; Physion: Bear et al. 2021).
  - Concepts: solidity, support (an unsupported block falls), contact causality, continuity, inertia.
  - Each is a 2 × 2 against matched possible events. An untrained model scores at chance (OBS 5.152: 0.46–0.56).
  - Done: direction 0.97, contact 0.73–0.82.
  - To add: support, solidity, continuity.
- **U8 hidden causes from few contacts** (Gopnik et al. 2004). After CausalWorld's do-interventions on mass and friction:
  - MU's felt estimate after two touches correlates with the truth at r ≥ 0.6;
  - its squeeze tracks it.
- **U9 acting when the surface changes** (IDEA.md §1a):
  - never-seen tasks (Meta-World ML45's five test tasks) and never-seen physics (CausalWorld space B);
  - success within two tries (IDEA.md M1).

### 3.2 Does it know itself, and what it knows?

- **K1 metacognition.** Before each attempt MU predicts its own success.
  - Calibration: Brier score, expected calibration error.
  - Resolution: meta-d′/d′, the standard measure of metacognitive sensitivity in people (Maniscalco & Lau 2012).
  - Threshold: M-ratio ≥ 0.6, above a confidence read from the world model alone.
- **K2 knowing what it does not know.** Confidence falls on never-seen kinds of object (the wall), and MU explores or asks exactly there.
  - Measure: AUROC of confidence for seen vs unseen ≥ 0.8.
- **K3 self vs world** (sense of agency, the comparator model: Blakemore, Wolpert & Frith 2002).
  - CausalWorld can change MU's own finger masses or the cube's mass.
  - MU must blame the right one: body-model surprise vs world-model surprise, ≥ 90%.
- **K4 faithful explanations.**
  - MU names the analog and the imagined outcome behind each choice.
  - Removing that analog from memory must change the choice (counterfactual faithfulness) at least 80% of the time.

### 3.3 Does emotion help it act?

- **E1 lesions at equal compute** (IDEA.md P3, M5). Emotion off (its state held at its mean, or shuffled) loses, each on its own measure:
  - safe deviation (done: +0.055);
  - strategy switching when stuck;
  - surprise-weighted memory.
  Memory off loses one-shot transfer but keeps physics: a double dissociation.
- **E2 dose and response.** Holding frustration (temperature) high or low, as optogenetic clamping does in animals, changes retrieval breadth, strategy switches and success monotonically.
  - Middle temperature is best where the first analog fails.
  - Low temperature is best where it works.
- **E3 appraisal signatures** (component process model: Scherer 2009; Moors et al. 2013). Event-triggered responses (IDEA.md C4: Cohen's d ≥ 0.8):
  - surprise after violated events;
  - frustration after blocked progress;
  - relief after recovery.
- **E4 somatic markers** (Bechara et al. 1997). After one or two slips with a grasp on a kind of object, choices shift away before the world model is retrained: the gut leads knowledge.
- **E5 where it should matter most:** volatile worlds (mid-episode shifts of physics), never-seen tasks, risky moves. Emotion's gain must be larger there (an interaction test, pre-registered).

### 3.4 Against the state of the art, on standard robotics benchmarks

| benchmark | what is compared |
|---|---|
| **Meta-World** (50 Sawyer-arm tasks) | sample efficiency against SEAR (2026), SimbaV2, TD-MPC2, DreamerV3, SAC; ML45 against RL² and PEARL |
| **CausalWorld** P0–P11 | against the published best of nine agents (pushing 0.804, picking 0.626, pick-and-place 0.40, stacking2 0.330) |
| **MIKASA-Robo** (ICLR 2026) | felt memory |

Learned parameters ≤ 1M against each baseline's size. Statistics: held-out seeds and tasks (a lockbox), paired bootstrap intervals, lesions at equal compute.

## 4. Predictions (pre-registered 2026-10-17, before any MU-3 data)

- **T1 one-shot transfer by isomorphism.**
  - Setup: after one successful lift in picking (from the parent's guidance or a reflex lift in play).
  - Prediction: MU lifts on its first try in pick-and-place and stacking2 at least 30% of the time. The random-search planner: 0% (OBS 5.152).
- **T2 composition.** Towers' second level is placed by mapping onto stacking, with no towers experience: success above the still hand's 0.20 on at least 40% of worlds.
- **T3 emotion as temperature.** Where the first analog fails (pick-and-place, a 10 cm wall), frustration-driven broadening finds a working plan in fewer tries than any fixed temperature.
- **T4 event-driven grip.**
  - Prediction: anticipatory squeeze from memory plus slip correction halves drops during carrying.
  - Lesion: memory off, or slip correction off.
- **T5 schemas.** After two compared successes, the induced schema transfers to a new kind of object at least as well as the better of the two source episodes.
- **T6 any robot.** An event sentence learned on TriFinger (CausalWorld pick) solves Meta-World pick-place within five episodes with the Sawyer hand model; RL baselines need about 10⁵ steps.
- **T7 double dissociation** (IDEA.md M5).
  - Memory off: loses T1 and T5, keeps U5.
  - Analogy off: loses T1 and T2, keeps within-task skill.
  - Emotion off: loses T3 and E1, keeps U5.
- **T8 size.** All of the above with under 1M learned parameters.

## 5. What would falsify MU-3

- T1 and T2 fail with memory and analogy on: structure mapping does not carry manipulation across tasks.
- A same-budget random-search planner matches MU-3 on T1–T6: thinking adds nothing.
- E1–E5 show no effect of emotion beyond what the same information gives without the emotion route (the decisive control of ADR-E45).
- K1 is no better than confidence read off the world model alone: there is no self-knowledge beyond the model.

## 6. Build order (about 14 weeks to ICML)

| weeks | what |
|---|---|
| 1 | relations, event segmentation, episodic memory, structure mapping, analog-seeded imagination, on CausalWorld's four tasks plus towers. T1, T2 |
| 2 | event-driven acting with anticipatory grip; emotion as temperature. T3, T4, E2 |
| 3 | schema induction; sleep replay. T5 |
| 4–5 | Meta-World: wrapper, Sawyer hand model from play, ML45 first; cross-robot transfer. T6, U9 |
| 6–10 | the full tests of §3 against the state of the art; lesions. T7, K1–K4, E1–E5 |
| 11–14 | paper |

## References

- Allen, K. R., Smith, K. A., & Tenenbaum, J. B. (2020). Rapid trial-and-error learning with simulation supports flexible tool use and physical reasoning. *PNAS*, 117(47), 29302–29310.
- Aston-Jones, G., & Cohen, J. D. (2005). An integrative theory of locus coeruleus–norepinephrine function: adaptive gain and optimal performance. *Annual Review of Neuroscience*, 28, 403–450.
- Baillargeon, R. (2004). Infants' physical world. *Current Directions in Psychological Science*, 13(3), 89–94.
- Battaglia, P. W., Hamrick, J. B., & Tenenbaum, J. B. (2013). Simulation as an engine of physical scene understanding. *PNAS*, 110(45), 18327–18332.
- Bear, D. M., et al. (2021). Physion: Evaluating physical prediction from vision in humans and machines. *NeurIPS Datasets and Benchmarks*.
- Bechara, A., Damasio, H., Tranel, D., & Damasio, A. R. (1997). Deciding advantageously before knowing the advantageous strategy. *Science*, 275, 1293–1295.
- Behrens, T. E. J., Woolrich, M. W., Walton, M. E., & Rushworth, M. F. S. (2007). Learning the value of information in an uncertain world. *Nature Neuroscience*, 10, 1214–1221.
- Blakemore, S.-J., Wolpert, D. M., & Frith, C. D. (2002). Abnormalities in the awareness of action. *Trends in Cognitive Sciences*, 6(6), 237–242.
- Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). Geometric deep learning: Grids, groups, graphs, geodesics, and gauges. arXiv:2104.13478.
- Csibra, G., & Gergely, G. (2009). Natural pedagogy. *Trends in Cognitive Sciences*, 13(4), 148–153.
- Damasio, A. R. (1994). *Descartes' Error: Emotion, Reason, and the Human Brain*. Putnam.
- Doumas, L. A. A., Hummel, J. E., & Sandhofer, C. M. (2008). A theory of the discovery and predication of relational concepts. *Psychological Review*, 115(1), 1–43.
- Doya, K. (2002). Metalearning and neuromodulation. *Neural Networks*, 15, 495–506.
- Ellis, K., et al. (2021). DreamCoder: Bootstrapping inductive program synthesis with wake-sleep library learning. *PLDI*.
- Falkenhainer, B., Forbus, K. D., & Gentner, D. (1989). The structure-mapping engine: Algorithm and examples. *Artificial Intelligence*, 41, 1–63.
- Flanagan, J. R., Bowman, M. C., & Johansson, R. S. (2006). Control strategies in object manipulation tasks. *Current Opinion in Neurobiology*, 16, 650–659.
- Fleming, S. M., & Daw, N. D. (2017). Self-evaluation of decision-making: A general Bayesian framework for metacognitive computation. *Psychological Review*, 124(1), 91–114.
- Forbus, K. D., Gentner, D., & Law, K. (1995). MAC/FAC: A model of similarity-based retrieval. *Cognitive Science*, 19, 141–205.
- Gentner, D. (1983). Structure-mapping: A theoretical framework for analogy. *Cognitive Science*, 7, 155–170.
- Gentner, D., Loewenstein, J., & Thompson, L. (2003). Learning and transfer: A general role for analogical encoding. *Journal of Educational Psychology*, 95(2), 393–408.
- Gick, M. L., & Holyoak, K. J. (1983). Schema induction and analogical transfer. *Cognitive Psychology*, 15, 1–38.
- Gopnik, A., et al. (2004). A theory of causal learning in children: Causal maps and Bayes nets. *Psychological Review*, 111(1), 3–32.
- Gottlieb, J., & Oudeyer, P.-Y. (2018). Towards a neuroscience of active sampling and curiosity. *Nature Reviews Neuroscience*, 19, 758–770.
- Herculano-Houzel, S. (2009). The human brain in numbers: a linearly scaled-up primate brain. *Frontiers in Human Neuroscience*, 3, 31.
- Hofstadter, D. R., & Mitchell, M. (1995). The Copycat project: A model of mental fluidity and analogy-making. In *Fluid Concepts and Creative Analogies*. Basic Books.
- Hofstadter, D. R., & Sander, E. (2013). *Surfaces and Essences: Analogy as the Fuel and Fire of Thinking*. Basic Books.
- Johansson, R. S., & Flanagan, J. R. (2009). Coding and use of tactile signals from the fingertips in object manipulation tasks. *Nature Reviews Neuroscience*, 10, 345–359.
- Johansson, R. S., & Westling, G. (1984). Roles of glabrous skin receptors and sensorimotor memory in automatic control of precision grip when lifting rougher or more slippery objects. *Experimental Brain Research*, 56, 550–564.
- Konidaris, G., Kaelbling, L. P., & Lozano-Pérez, T. (2018). From skills to symbols: Learning symbolic representations for abstract high-level planning. *JAIR*, 61, 215–289.
- Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences*, 20(7), 512–534.
- Lake, B. M., Ullman, T. D., Tenenbaum, J. B., & Gershman, S. J. (2017). Building machines that learn and think like people. *Behavioral and Brain Sciences*, 40, e253.
- Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach for estimating metacognitive sensitivity from confidence ratings. *Consciousness and Cognition*, 21(1), 422–430.
- Mattar, M. G., & Daw, N. D. (2018). Prioritized memory access explains planning and hippocampal replay. *Nature Neuroscience*, 21, 1609–1617.
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*, 102(3), 419–457.
- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences. *Annual Review of Neuroscience*, 27, 1–28.
- Meltzoff, A. N. (2007). 'Like me': a foundation for social cognition. *Developmental Science*, 10(1), 126–134.
- Mitchell, M. (1993). *Analogy-Making as Perception: A Computer Model*. MIT Press.
- Moors, A., Ellsworth, P. C., Scherer, K. R., & Frijda, N. H. (2013). Appraisal theories of emotion: State of the art and future development. *Emotion Review*, 5(2), 119–124.
- Nassar, M. R., Wilson, R. C., Heasly, B., & Gold, J. I. (2010). An approximately Bayesian delta-rule model explains the dynamics of belief updating in a changing environment. *Journal of Neuroscience*, 30(37), 12366–12378.
- Oudeyer, P.-Y., Kaplan, F., & Hafner, V. V. (2007). Intrinsic motivation systems for autonomous mental development. *IEEE Transactions on Evolutionary Computation*, 11(2), 265–286.
- Pastra, K., & Aloimonos, Y. (2012). The minimalist grammar of action. *Philosophical Transactions of the Royal Society B*, 367, 103–117.
- Pearl, J. (2009). *Causality* (2nd ed.). Cambridge University Press.
- Piloto, L. S., Weinstein, A., Battaglia, P., & Botvinick, M. (2022). Intuitive physics learning in a deep-learning model inspired by developmental psychology. *Nature Human Behaviour*, 6, 1257–1267.
- Riochet, R., et al. (2022). IntPhys 2019: A benchmark for visual intuitive physics understanding. *IEEE TPAMI*, 44(9), 5016–5025.
- Scherer, K. R. (2009). The dynamic architecture of emotion: Evidence for the component process model. *Cognition and Emotion*, 23(7), 1307–1351.
- Silver, T., et al. (2023). Predicate invention for bilevel planning. *AAAI*.
- Simeonov, A., et al. (2022). Neural descriptor fields: SE(3)-equivariant object representations for manipulation. *ICRA*.
- Spelke, E. S., & Kinzler, K. D. (2007). Core knowledge. *Developmental Science*, 10(1), 89–96.
- Tse, D., et al. (2007). Schemas and memory consolidation. *Science*, 316, 76–82.
- Wang, D., Walters, R., & Platt, R. (2022). SO(2)-equivariant reinforcement learning. *ICLR*.
- Wilson, M. A., & McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science*, 265, 676–679.
- Yu, A. J., & Dayan, P. (2005). Uncertainty, neuromodulation, and attention. *Neuron*, 46, 681–692.
