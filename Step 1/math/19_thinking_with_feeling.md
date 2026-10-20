# math/19 — MU thinks with feeling: gut feelings and isomorphic thinking, by thought experiments (ADR-E59)

Dawit, 2026-10-20: *"robots that think will be a good future, not internet-sized models that are good world models
... two things I want to extremely highlight in my idea: emotions (as well as gut feeling) and isomorphic thinking ...
I want to be extremely, geniusly innovative."* MU is Dawit Chun's idea.

This note designs the next MU. It keeps what MU-3 built (math/18): the learned object and hand models, felt memory,
acting by contact events, and MU v4's emotion. It changes what thinking *is*.

---

## 0. Why: three problems, each made measurable

The motivation, in Dawit's three points (2026-10-20), stress-tested:

1. **Brittleness.** Modern world models and policies fail as soon as the world moves off their training.
   - V-JEPA 2's box grasp succeeded 25% of the time, and an independent re-run got 0 of 5 on five setups.
   - Meta-World scores move with the benchmark's version (TD-MPC2: 0.96 vs 0.79).
   - CausalWorld's trained agents collapse when the physics shifts.

   *Measured by:* success as the world shifts away from training (CausalWorld's twelve protocols), recovery after a
   mid-episode change, and never-seen tasks.
2. **Understanding.** Video world models learn appearance, not physics: Physics-IQ finds their physical understanding
   "severely limited and unrelated to visual realism", and on IntPhys 2 humans score 96% against the best model's 57%.
   RL world models serve one task's value, with no objects, no causes and no hidden properties.

   *Measured by:* right answers to "what if?" questions, surprise at impossible events, hidden properties felt,
   transfer by structure rather than appearance.
3. **Cost.** The point is not "fewer parameters": the brain is not small. A robot that walks around freely must
   - learn from a handful of experiences (it cannot collect internet-scale interaction);
   - adapt in the middle of a task (a billion-weight model cannot update from three experiences);
   - think on its own battery, in real time.

   *Measured by:* experience used, gradient updates needed at test time (zero for MU), learned parameters, compute
   per decision.

**The thesis.** Kenneth Craik (1943) proposed that a mind carries "a small-scale model of external reality and of its
own possible actions" and uses it "to try out various alternatives". Modern world models kept the model and dropped
the thinking. MU thinks with it, in two ways that teach each other:
- **isomorphic thinking**, slow and explicit: seeing a new situation as the same causal story as one already felt, by
  thought experiments in its small model;
- **gut feeling and emotion**, fast and felt: knowing at once how an option will feel, from what it has felt before,
  and deciding how to think: how hard, how loosely, when to change frame, what to remember.

---

## 1. The principle: two minds that teach each other

| | the gut (fast) | isomorphic thinking (slow) |
|---|---|---|
| what it does | values an option at once, by how alike options felt | maps the scene's causal structure onto a felt story, and infers what to do and expect |
| how | retrieval of felt instances in a felt-similarity space (no imagination) | thought experiments in the learned models, then structure mapping |
| cost | almost nothing | a few thousand imagined steps |
| fails | in situations unlike any it has felt | when no story maps, or the model is wrong |
| human analog | somatic markers (Damasio 1994; Bechara et al. 1997); recognition-primed decisions (Klein 1998) | structure mapping (Gentner 1983); analogy with slippage (Hofstadter & Mitchell 1995) |

**Emotion decides which mind acts** (uncertainty-based arbitration: Daw, Niv & Dayan 2005).
- When the gut is confident and the feeling is calm, MU acts on the gut.
- When the gut is unsure, MU is surprised, or progress stalls, the slow mind thinks.
- At an impasse, emotion has the slow mind re-describe the scene: the MU jump.

**Thinking teaches the gut.** Every outcome of slow thinking is written as felt instances. Pairs of situations the
slow mind mapped onto each other are pulled together in the gut's felt space. So the gut gradually comes to feel the
structure that reasoning found:
- what was deliberate becomes intuitive (automatization as instance retrieval: Logan 1988; knowledge compilation:
  Anderson 1982);
- the gut's similarity shifts from appearance to structure. This is the relational shift children show (Gentner
  1988), produced here by the architecture itself and testable (F2).

**Feeling guides thinking.** The gut prunes the candidates slow thinking considers (bad memories first: somatic
markers). A wrong gut feeling, a surprise, triggers slow thinking, and its correction is itself felt and written.

---

## 2. The machine

### 2.1 The small model of reality (built: math/18, OBS 5.152)

- An object-centric world model: interaction networks, five members, 198k parameters.
- A learned hand model: 110k parameters, from play.

They explain 78–96% of held-out motion, unseen tasks as well as seen ones.

**One addition: fast online adaptation of hidden properties within an attempt.** The felt load of OBS 5.156 (how far
the hand falls short under a block) is the first example. Each is felt once and remembered with the object's kind, as
the cerebellum adapts a forward model within minutes (Wolpert, Ghahramani & Jordan 1995).

### 2.2 Seeing structure by thought experiments

Before acting, MU interrogates its model with a small innate repertoire of imagined interventions. These are the
kinds of experiment infants run on objects, and the exploratory procedures adults use (Lederman & Klatzky 1987).
Every relation is the learned model's answer, never a predicate we wrote.

| probe (imagined, a few steps each) | relation it yields |
|---|---|
| push X from each side | free(X); constrained(X, axis): a drawer, a door, a lever; fixed(X); moves-with(Y, X) |
| pinch X and lift | liftable(X), or too-heavy(X), with the felt load |
| remove X | supports(X, Y): Y falls |
| reach X's faces | reachable(X), or out-of-reach(X) |
| hold X and move it into Y | tool(X, Y): Y moves |
| carry X toward G | blocked(X, G, by W) |

The result is a small graph whose nodes are the hand, the objects, the goal and the fixed things, and whose edges are
these relations, each with a strength. Cost: at most 5 objects × 6 probes × 8 directions × 10 steps, about 2,400
imagined steps in one batch.

**The goal's relation is a hypothesis.** Which thing must reach the goal (the hand, object 1, or object 2 with object
1 as a tool) is inferred from the reward MU feels (§2.6), and when the goal is hidden, so is its place.

### 2.3 Felt causal stories (memory)

An episode is no longer a grip. It is a short story with roles:
- the graph at the start, its entities in **roles** (target, tool, obstacle, support, hand);
- the **action sentence**: contact events in role terms ("contact the target on the side away from the goal, push
  along the goal's direction");
- the **relation changes** achieved (at(target, goal) became true);
- the **emotional arc**: the feeling and the appraisal events over time (surprise, frustration, relief);
- the felt parameters (squeeze, load) and the outcome's valence.

Episodes are written once, from play and from every attempt in life and in tests. That is lifelong memory, the
biggest gap in MU-3 (the code review of 2026-10-20 found that MU-3 never writes its own experience).

### 2.4 Isomorphic thinking: structure mapping with slippage

1. **Retrieve.** Find candidate stories whose graphs share relation types with the present one (a cheap content vector
   of relation counts: MAC/FAC, Forbus, Gentner & Law 1995). The gut adds its own candidates (§2.6).
2. **Map.** Enumerate correspondences between a story's roles and the present entities (at most 5! = 120) and score
   each:
   - every matched relation counts;
   - relations tied into a causal chain count double (tool(X, Y) with moves-with(Y, X)): Gentner's systematicity;
   - a substituted relation costs its slippage distance (constrained ↔ free, push ↔ pull, liftable ↔ pushable);
     these distances start innate and are learned from co-success;
   - unmatched relations cost.
3. **Infer.** Bind the story's action sentence to the present entities: a plan sketch, plus the relation changes to
   expect. The models fill in the continuous details, with a small local search around the analog's values (SSUP:
   Allen, Smith & Tenenbaum 2020).
4. **Expect.** The mapped story predicts what will happen. A violation is a specific surprise ("it should have slid;
   it rotated"), and it revises the story's mapping.
5. **Abstract.** Two successful stories mapped onto each other give their common subgraph and their shared sentence,
   with variables: a schema, retrieved first afterwards (Gick & Holyoak 1983; Gentner, Loewenstein & Thompson 2003).
6. **Re-describe: the MU jump.** When no story maps well and the feeling is impasse, MU re-runs its thought experiments
   under another frame:
   - "what if that were a tool?" (probe tool(X, ·) for every X);
   - "what if I cleared the way first?" (remove and blocked probes);
   - "what if I pushed instead of lifting?"
   Then it maps again. This is representational change at an impasse (Ohlsson 1992), and stepping outside the system
   as in the MU puzzle.

MU-3's `map_grip` (two fingers on opposite faces, roles may slip) becomes one case of this: the mapping of a pinch
story onto a block.

### 2.5 Feeling (built: MU v4, ADR-E57)

- **The feeling z:** a recurrent state trained only to forecast the body (energy, wear, death), with an 8-dimensional
  bottleneck, from MU v4.
- **Plus explicit appraisals** (Scherer 2009), computed from MU's own models:
  - progress against expectation;
  - surprise of the world model against surprise of its own hand (the world did it, or I did);
  - coping, the best imagined plan's predicted success;
  - need, the body's drive.

The **emotional arc** of an episode is the trajectory of feeling and appraisals. It is part of every story (§2.3), and
it is mapped like any other structure (§2.6, predicaments).

### 2.6 The gut feeling

- **Felt similarity.** An embedding φ(situation, option) in which two options are close when acting on them felt alike:
  the same body outcomes, the same arc. This is a bisimulation-style metric, grounded in the body (Ferns, Panangaden
  & Precup 2004; Zhang et al. 2021). It is "alike means acts alike on my body" (IDEA.md).
- **The gut value** of an option is retrieved from felt instances near it in φ: kernel-weighted valence, with its
  confidence (density and agreement). It is instant, with no imagination. Instance retrieval is how expertise becomes
  automatic (Logan 1988).
- **Somatic markers.** One bad outcome writes a strong negative instance, so similar options are avoided at once,
  before the world model is retrained and before the slow mind can say why (Bechara et al. 1997).
- **Predicaments.** A strategy change that ended a predicament is written under the arc before it: stuck, slipping,
  won't come up, nearly there. In a new task, the same arc recalls what resolved it. This is isomorphism between
  *struggles*: two tasks that look nothing alike can share the shape of the difficulty and its way out.
- **Goals from feel.** The gut also learns, from the reward felt along a try, which relation the goal is about, and
  when the goal is hidden, where it lies (ML45).

### 2.7 Emotion governs thought (MU v4's mental acts, given their real jobs)

| mental act | in this design |
|---|---|
| think | fast or slow: the gut's confidence threshold; the probe budget; imagination's depth |
| risk | how literally to map: slippage temperature (Copycat); bold or cautious moves |
| plast | how strongly to write: relief tagging (below) and the gut's learning rate |
| commit | persist with the mapped story, or not |
| jump | re-describe the scene (§2.4 step 6) |
| social | ask the parent: a demonstration is a story in another body, mapped "like me" (Meltzoff 2007) |

The feeling's forecasts choose these acts and depart from habit only on sure evidence (safe κ, ADR-E57).

**Relief tagging.** When a predicament ends, the strategy change made just before is tagged as its resolution, as
strongly as the trouble was deep and the relief large. A strong later event consolidates the memory of what came just
before it (synaptic tagging: Frey & Morris 1997; behavioural tagging: Moncada & Viola 2007; emotional consolidation:
McGaugh 2004). One escape is enough.

### 2.8 The parent: where feeling and isomorphic thinking meet another mind

Dawit, 2026-10-20: *"the parent-child relation ... is also extremely important in intelligence."*

The evidence agrees:
- 2.5-year-olds match chimpanzees on physical problem solving, but far exceed them in learning from others (Herrmann
  et al. 2007). Human intelligence is largely cultural learning (Tomasello 1999).
- Infants are built to learn from being shown (natural pedagogy: Csibra & Gergely 2009) and by seeing others as "like
  me" (Meltzoff 2007).
- Adults fit their help to what the child can almost do (scaffolding: Wood, Bruner & Ross 1976; Vygotsky 1978).
- Fear is learned by watching another's fear (Olsson & Phelps 2007), and infants cross a visual cliff or not by their
  mother's face (Sorce et al. 1985).

MU v4 had a parent who feeds, soothes and guides the hand, answers a look with its feeling, and weans. Here the parent
joins both minds:
1. **A demonstration is a story in another body, mapped "like me".** The parent's attempt is written as a felt causal
   story (§2.3), and the child maps it with the same structure mapping as its own memories (§2.4). The parent's body
   slips onto the child's: finger onto pad, three fingers onto two. What carries over is the event sentence and the
   roles (who touched what, what moved, what changed), never the joint angles.

   Because the sentence is body-free, a parent of another kind can teach: a TriFinger parent, a Sawyer child.
2. **Social referencing writes the child's gut.** When the child looks to the parent (the call), the parent's felt
   value of the situation is written into the child's gut as an instance with the parent's valence: a vicarious
   somatic marker. The child avoids what the parent fears before it fails itself.
3. **Scaffolding and weaning.** The parent helps when the child's predicament calls for it (stuck, slipping), with the
   help it can almost use, and less as the child grows: care costs rise with age (MU v4).
4. **Generations.** A grown child becomes the next parent, and its stories and schemas pass on: the cultural ratchet
   (Tomasello 1999; Tennie, Call & Tomasello 2009).

**Fairness on the standard benchmarks.** The parent teaches only on training tasks, never on test tasks, so ML45's
five stay unseen. Results are reported with and without the parent. Results that use demonstrations are compared with
methods that also use demonstrations (one-shot imitation: Duan et al. 2017; cross-embodiment: Zakka et al. 2021).

---

## 3. Innate and learned

**Innate**, stated plainly:
- the kinds of thought experiment (push, lift, remove, reach, hold-and-move, carry);
- the roles (target, tool, obstacle, support);
- the contact-event grammar (Johansson & Flanagan 2009);
- the reflexes;
- the mental acts' knobs;
- the initial slippage distances.
This is core knowledge of the kind infants are born with (Spelke & Kinzler 2007), the same for every task and robot.

**Learned:**
- the models, and therefore every relation;
- every story, schema and felt instance;
- the felt-similarity space;
- the slippage distances, refined by co-success;
- when to trust the gut, when to think, when to jump (the feeling's forecasts).

---

## 4. What it builds on, and what is new

| line of work | what we take | what is new here |
|---|---|---|
| Craik 1943; model-based RL (Dreamer, TD-MPC2); SSUP | a small model of reality, used to try out alternatives | the model is used for understanding (thought experiments that find causal structure), not only to score rollouts |
| interventions and causal discovery (Pearl 2009); predicate invention (Konidaris et al. 2018; Silver et al. 2023) | relations as answers to interventions | a robot's relations discovered by imagined interventions in its own learned object model |
| structure mapping (Gentner 1983; SME), Copycat, Gick & Holyoak | systematicity, slippage, schemas from two cases | analogy over self-discovered causal graphs of physical scenes, on robot benchmarks; mapping of emotional arcs (predicaments) |
| somatic markers (Damasio; Bechara); dual process (Kahneman); recognition-primed decisions (Klein) | gut feelings as fast felt evaluations | a learned felt-similarity space, grounded in the body, that slow reasoning trains, reproducing the relational shift |
| thinking fast and slow with search (ExIt: Anthony, Tian & Barber 2017; AlphaZero) | slow search distilled into a fast evaluator | the slow process is causal analogy, and what is distilled is felt causal stories, not move probabilities; emotion arbitrates |
| arbitration between systems (Daw, Niv & Dayan 2005) | trust the more certain system | the arbiter is a feeling learned from the body |
| emotion in RL (Moerland, Broekens & Jonker 2018); homeostatic RL (Keramati & Gutkin 2014) | affect derived from homeostasis and appraisal | emotion as the governor of thinking and memory: fast or slow, how loosely to map, when to re-describe, relief tagging, predicament memory |
| episodic control (MFEC, NEC), case-based reasoning; Robo-ABC (Ju et al. 2024) | one-shot memory; analogy by retrieval and contact mapping | memories are felt causal stories with emotional arcs, written for life, and recalled by structure and by feeling |
| insight (Ohlsson 1992; Knoblich et al. 1999) | representational change at an impasse | an evaluated robot that changes frame when its feeling says impasse |
| natural pedagogy, "like me", scaffolding, social referencing (Csibra & Gergely; Meltzoff; Wood, Bruner & Ross; Sorce et al.; Olsson & Phelps) | learning from a parent's demonstration and feeling | a demonstration mapped as a felt causal story by structure, even across robots; the parent's feeling written into the child's gut; generations that ratchet |
| one-shot and cross-embodiment imitation (Duan et al. 2017; Zakka et al. 2021) | learning from one demonstration, in another body | mapping at the level of events and roles, by the same machinery as the child's own memories |

A literature check (2026-10-20) found neither an RL agent that keys episodic memory on its affective state and tests
transfer across tasks, nor an evaluated RL agent with impasse-driven re-representation. That was a quick check; a full
review comes before any claim of priority in the paper.

---

## 5. Predictions (pre-registered 2026-10-20, before any data from this design)

**Every prediction is measured on standard benchmarks made by others** (Dawit, 2026-10-20):
- CausalWorld (Ahmed et al., ICLR 2021), with its own protocols P0–P11 and its own space-A and space-B interventions;
- Meta-World (Yu et al., CoRL 2019; Meta-World+, NeurIPS 2025), MT10, MT50, ML10 and ML45, with its own evaluator;
- OGBench (Park et al., ICLR 2025), its cube and scene tasks, with its own datasets and evaluation goals.

The toy world (`scripts/toy_pinch.py`) is only for unit checks of the code, in seconds, and never a result.

Where each signature is measured:

| prediction | measured on |
|---|---|
| F1 automatization | over MU's life on Meta-World's 45 ML45 training tasks, and on CausalWorld's four tasks |
| F2 relational shift | the felt-similarity space, on the episodes of those same standard tasks |
| F3 gut before knowledge | CausalWorld's mass and friction interventions (its space A and B): grips that dropped a block |
| F4 predicament transfer | from the 45 training tasks to ML45's 5 test tasks, with vs without predicament memory |
| F5 insight | CausalWorld's heavy-block protocols (P2, P8: lifting fails), and OGBench goals that are occupied |
| F6, F7 | ML45 and CausalWorld, as stated |


**Signatures of the two minds:**
- **F1 automatization.** Over a life, the share of decisions taken by the gut rises from under 20% to over 60%, with no
  loss of success, and compute per decision falls at least 5×, following a power law of practice (Logan 1988).
- **F2 the relational shift.** Early in life the gut's nearest instances are alike in appearance (sizes, positions);
  later, in structure (the same causal graph). Measured by how well φ-distances agree with structural similarity vs
  surface similarity; structure must overtake surface within the life.
- **F3 the gut before knowledge.** After one or two bad outcomes with a kind of option, the gut avoids it before the
  world model is retrained and before the slow mind's mapping changes (Bechara et al. 1997).
- **F4 predicament transfer.** One felt resolution in task A shortens the impasse in a task B with a different
  structure but the same predicament by at least 50%, against MU without predicament memory.
- **F5 insight.** In variants where the first frame provably fails (too heavy to lift, goal occupied, out of reach),
  impasse leads to re-description and then a sudden success: a change point in success over tries, with the
  re-description event just before it.

**On the benchmarks** (ICML plan, ADR-E58):
- **F6 never-seen tasks.** Meta-World ML45 ≥ 60% after its 10 adaptation episodes (the best published is about 40%).
  For each task, the story MU mapped is named, and removing it changes the choice ≥ 80% of the time (K4).
- **F7 brittleness.** On CausalWorld, MU holds within 10 points of its P0 score over the space-B protocols, where the
  published agents fall by 30–60 points.

**Learning from the parent** (Meta-World training tasks and CausalWorld, standard tasks; never ML45's test tasks):
- **F8 one demonstration.** After one demonstration on a new instance of a training task, the child's success on its
  own next try is at least twice its success without the demonstration.
- **F9 "like me", across robots** (stretch). A story demonstrated by a TriFinger parent in CausalWorld picking is
  mapped by a Sawyer child in Meta-World pick-place, and the child's first try beats its first try with no
  demonstration.
- **F10 social referencing.** After one alarm from the parent about an option (a grip that drops a heavy block), the
  child avoids that option at its first encounter, with no failure of its own, in at least 80% of cases.
- **F11 the ratchet.** A second-generation child, raised by a grown MU, reaches the first generation's final success
  in at most half the life.

**Lesions at equal compute.** Each part removed must lose its own prediction:

| lesion | must lose |
|---|---|
| gut off (slow mind only) | F1 (compute stays high); F3 |
| slow mind off (gut only) | F6 on structurally new tasks; F5 |
| felt similarity replaced by geometric similarity | F2, F4 |
| emotion's arbitration replaced by a fixed threshold | F1's balance, E1 |
| re-description off | F5 |
| predicament memory off | F4 |
| relief tagging off | one-shot learning of coping (F4's single felt resolution) |
| parent off | F8, F10, F11 |
| demonstration copied by surface (positions and joint angles), not mapped by structure | F8 across layouts; F9 |
| social referencing off | F10 |

## 6. What would falsify it

- The gut alone matches full MU on never-seen tasks: slow thinking adds nothing.
- The slow mind alone matches full MU in both success and compute: the gut adds nothing.
- φ stays surface-based all life: thinking does not teach feeling.
- Emotion's arbitration does no better than a fixed threshold: the feeling governs nothing.
- Probed relations are no better than random graphs for retrieval and mapping: the thought experiments see nothing.

---

## 7. Build order (inside the ICML plan)

What exists and is reused:
- `ObjectWorld` and `HandWorld` (the models probed);
- `imagine` (the rollouts);
- `Memory` and `Episode` (extended to stories);
- `map_grip` (the first mapping);
- `Mind3` (feeling, acts, safe κ);
- `train_affect` (the feeling's learning);
- the Meta-World adapter (OBS 5.157).

| weeks | what | unit check (Mac, seconds) |
|---|---|---|
| 1 | thought-experiment probes and the scene graph; lifelong story memory | the toy world: free, constrained, support, tool relations found from a learned model |
| 2 | structure mapping, candidate inference, schemas; the contact grammar beyond pinching | a story learned in one toy layout transfers to a permuted and rotated layout, by structure |
| 3 | the gut: φ, instance retrieval, somatic markers, predicaments; emotion's arbitration; relief tagging | F1 and F3 on toy lives |
| 4–6 | Meta-World: probes on articulated objects, goals from feel; MT10, then ML45 | |
| 5–6 | the parent: demonstrations mapped like me; social referencing into the gut | F8 and F10 on toy lives |
| 6–8 | F1–F11 and the lesions, on CausalWorld, Meta-World and OGBench; generations (F11) in the life | |

**Built on the Sawyer (2026-10-20/21, with the thought experiments in a copy of the simulator; OBS 5.160–5.166).**

| piece of this design | where | what it became |
|---|---|---|
| §2.2 thought experiments | `mw_probe.probe_world` | press 8 ways and down, and lift, each compared with doing nothing; each push counted once, by its first motion |
| §2.2 "carry X toward G: blocked" | `mw_probe.goal_relations`, `detour` | imagining the end: the goal in the air, inside, raised, sunken or level; the ways straight and over blocked or clear; when both are blocked, a way around |
| §2.3 stories from play | `mw_mind.play`, `own_goals` | autotelic play: goals of MU's own where imagination says a thing could rest, and in the air |
| §2.4 mapping by structure and purpose | `MWMind.candidates` | stories ranked by structure fit, how they went, and their way against the goal's way |
| §2.6 the gut and somatic markers | `MWMind._episode` | a stuck try on a task is frustration, at MARK; whether a try came after a failure is part of the situation |
| §2.6 goals from feel | `mw_feel.Feel`, `MWMind.live` | all-else-equal comparisons of remembered moments; hand-only moments say whether the goal is the hand's or a thing's; every thing is tested before the hand is concluded; a constrained thing's goal lies on its felt path |
| §2.4 step 6, the impasse | `candidates` (no story maps), `detour` | every verb ranked by its record and the gut; a way around when both ways are blocked |
| meta-training | `mw_mind.practice` | the training tasks practised with the goal hidden and the reward felt, never told success |

Not yet built on the Sawyer:
- learned world and hand models in place of the simulator;
- re-description for tools ("that stick as my hand");
- the parent;
- motor schemas whose parameters MU varies and keeps (the remaining failures are motor: OBS 5.165).

---

## References

- Allen, K. R., Smith, K. A., & Tenenbaum, J. B. (2020). Rapid trial-and-error learning with simulation supports flexible tool use and physical reasoning. *PNAS*, 117(47), 29302–29310.
- Anderson, J. R. (1982). Acquisition of cognitive skill. *Psychological Review*, 89(4), 369–406.
- Anthony, T., Tian, Z., & Barber, D. (2017). Thinking fast and slow with deep learning and tree search. *NeurIPS*.
- Bechara, A., Damasio, H., Tranel, D., & Damasio, A. R. (1997). Deciding advantageously before knowing the advantageous strategy. *Science*, 275, 1293–1295.
- Csibra, G., & Gergely, G. (2009). Natural pedagogy. *Trends in Cognitive Sciences*, 13(4), 148–153.
- Craik, K. J. W. (1943). *The Nature of Explanation*. Cambridge University Press.
- Damasio, A. R. (1994). *Descartes' Error*. Putnam.
- Daw, N. D., Niv, Y., & Dayan, P. (2005). Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control. *Nature Neuroscience*, 8, 1704–1711.
- Duan, Y., et al. (2017). One-shot imitation learning. *NeurIPS*.
- Ferns, N., Panangaden, P., & Precup, D. (2004). Metrics for finite Markov decision processes. *UAI*.
- Forbus, K. D., Gentner, D., & Law, K. (1995). MAC/FAC: A model of similarity-based retrieval. *Cognitive Science*, 19(2), 141–205.
- Frey, U., & Morris, R. G. M. (1997). Synaptic tagging and long-term potentiation. *Nature*, 385, 533–536.
- Gentner, D. (1983). Structure-mapping: A theoretical framework for analogy. *Cognitive Science*, 7(2), 155–170.
- Gentner, D. (1988). Metaphor as structure mapping: The relational shift. *Child Development*, 59(1), 47–59.
- Gentner, D., Loewenstein, J., & Thompson, L. (2003). Learning and transfer: A general role for analogical encoding. *Journal of Educational Psychology*, 95(2), 393–408.
- Gick, M. L., & Holyoak, K. J. (1983). Schema induction and analogical transfer. *Cognitive Psychology*, 15(1), 1–38.
- Herrmann, E., Call, J., Hernández-Lloreda, M. V., Hare, B., & Tomasello, M. (2007). Humans have evolved specialized skills of social cognition: The cultural intelligence hypothesis. *Science*, 317, 1360–1366.
- Hofstadter, D. R., & Mitchell, M. (1995). The Copycat project. In *Fluid Concepts and Creative Analogies*. Basic Books.
- Johansson, R. S., & Flanagan, J. R. (2009). Coding and use of tactile signals from the fingertips in object manipulation tasks. *Nature Reviews Neuroscience*, 10, 345–359.
- Ju, Y., et al. (2024). Robo-ABC: Affordance generalization beyond categories via semantic correspondence for robot manipulation. *ECCV*.
- Keramati, M., & Gutkin, B. (2014). Homeostatic reinforcement learning for integrating reward collection and physiological stability. *eLife*, 3, e04811.
- Klein, G. (1998). *Sources of Power: How People Make Decisions*. MIT Press.
- Knoblich, G., Ohlsson, S., Haider, H., & Rhenius, D. (1999). Constraint relaxation and chunk decomposition in insight problem solving. *JEP: Learning, Memory, and Cognition*, 25(6), 1534–1555.
- Konidaris, G., Kaelbling, L. P., & Lozano-Pérez, T. (2018). From skills to symbols: Learning symbolic representations for abstract high-level planning. *JAIR*, 61, 215–289.
- Lederman, S. J., & Klatzky, R. L. (1987). Hand movements: A window into haptic object recognition. *Cognitive Psychology*, 19(3), 342–368.
- Logan, G. D. (1988). Toward an instance theory of automatization. *Psychological Review*, 95(4), 492–527.
- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences. *Annual Review of Neuroscience*, 27, 1–28.
- Meltzoff, A. N. (2007). "Like me": A foundation for social cognition. *Developmental Science*, 10(1), 126–134.
- Moerland, T. M., Broekens, J., & Jonker, C. M. (2018). Emotion in reinforcement learning agents and robots: A survey. *Machine Learning*, 107, 443–480.
- Moncada, D., & Viola, H. (2007). Induction of long-term memory by exposure to novelty requires protein synthesis: Evidence for a behavioral tagging. *Journal of Neuroscience*, 27(28), 7476–7481.
- Ohlsson, S. (1992). Information-processing explanations of insight and related phenomena. In M. Keane & K. Gilhooly (Eds.), *Advances in the Psychology of Thinking*. Harvester Wheatsheaf.
- Olsson, A., & Phelps, E. A. (2007). Social learning of fear. *Nature Neuroscience*, 10(9), 1095–1102.
- Pearl, J. (2009). *Causality* (2nd ed.). Cambridge University Press.
- Scherer, K. R. (2009). The dynamic architecture of emotion: Evidence for the component process model. *Cognition and Emotion*, 23(7), 1307–1351.
- Silver, T., et al. (2023). Predicate invention for bilevel planning. *AAAI*.
- Sorce, J. F., Emde, R. N., Campos, J., & Klinnert, M. D. (1985). Maternal emotional signaling: Its effect on the visual cliff behavior of 1-year-olds. *Developmental Psychology*, 21(1), 195–200.
- Spelke, E. S., & Kinzler, K. D. (2007). Core knowledge. *Developmental Science*, 10(1), 89–96.
- Tennie, C., Call, J., & Tomasello, M. (2009). Ratcheting up the ratchet: On the evolution of cumulative culture. *Philosophical Transactions of the Royal Society B*, 364, 2405–2415.
- Tomasello, M. (1999). *The Cultural Origins of Human Cognition*. Harvard University Press.
- Vygotsky, L. S. (1978). *Mind in Society*. Harvard University Press.
- Wolpert, D. M., Ghahramani, Z., & Jordan, M. I. (1995). An internal model for sensorimotor integration. *Science*, 269, 1880–1882.
- Wood, D., Bruner, J. S., & Ross, G. (1976). The role of tutoring in problem solving. *Journal of Child Psychology and Psychiatry*, 17(2), 89–100.
- Zhang, A., McAllister, R., Calandra, R., Gal, Y., & Levine, S. (2021). Learning invariant representations for reinforcement learning without reconstruction. *ICLR*.

(References cited from memory are to be checked against their publishers before submission, as `docs/REFERENCES.md`
requires.)
- Zakka, K., et al. (2021). XIRL: Cross-embodiment inverse reinforcement learning. *CoRL*.
