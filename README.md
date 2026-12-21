# MU: Learning a World Model from Play, with Surprise-Gated Memory Reliability

IGEN builds **MU**, a mind for robot manipulation. MU learns a model of its own body and of the world, and acts by
imagining what its movements will do. An earlier version, MU v4, also had a body it could lose and grew an emotion
from it; the later minds behind most results below feel more simply, through frustration and a gut feeling.
MU is tested on [CausalWorld](https://github.com/rr-learning/CausalWorld), a simulated TriFinger robot benchmark
with standardized evaluation protocols, against published reinforcement-learning agents.

![MU on four of CausalWorld's evaluation protocols](figures/causalworld_life/mu_record_protocols_grid.gif)

*MU pushing the cube onto its goal (the green silhouette) by imagination, on four of CausalWorld's evaluation
protocols: the default task (P0), a new goal (P5), and two kinds of world never seen in training (P6, unseen
positions; P11, everything unseen). One episode of each, the first of its protocol's test.*

## Results

Predictions are written down before every run, and every result, pass or fail, is logged in
[`docs/OBS.md`](docs/OBS.md).

### CausalWorld: above every published agent on both tasks, on worlds never seen

Measured as pre-registered (`docs/OBS.md` 5.218–5.219, 5.232, 5.242–5.285):
- **The setup:** five lives, each with its own play in the training space only, its own models and a parent. Each
  declared measurement runs once, on a fresh lockbox of worlds never used before. The paper's numbers will come from
  one final declared run (ADR-E78); every earlier one is reported beside it.
- **Pushing: 0.882** [0.874, 0.890] (IQM 0.908; lockbox worlds 350–399, after practice). SAC, the best single
  published agent, scores 0.723. The best of nine agents chosen per protocol (an oracle no single agent reaches)
  scores 0.804, below MU's whole interval. MU is above that oracle on 8 of the 12 protocols.
- **Picking: 0.644** [0.630, 0.657] (IQM 0.673), against PPO's 0.614 and the oracle's 0.626: MU's whole interval is
  above both. It is far ahead on the protocols outside the published agents' training space, and still behind inside
  it, most of all with heavy blocks (0.26 against 0.66).
- **Practice did it** (ADR-E81; `docs/OBS.md` 5.265, 5.270): on the same never-seen worlds, practice adds +0.086
  [+0.071, +0.102] on picking (5 of 5 lives) and +0.048 [+0.038, +0.059] on pushing (4 of 5). Without it MU scores
  0.557 and 0.834, as in the earlier declared run on worlds 300–349 (0.557 and 0.825).
- **Before practice: the body's grip-force control, and a squeeze chosen by feel.**
  - Squeezed hard, the robot's position-controlled fingers spend their torque squeezing and cannot move what they hold.
    MU now grips harder only when a held block slips or sinks, and holds it more lightly while it will not come
    (+0.097 on pushing, +0.138 on picking; `docs/OBS.md` 5.243–5.246).
  - Some lives still squeezed too hard from their first grip. Two things pinned the squeeze: a floor lent by the
    life's stories, which ratcheted up over the life, and imagination preferring hard grips because it looked only as
    far as the lift. Now a squeeze recalled from other tasks is no floor, the gentler of grips imagined alike is taken,
    the lightest squeeze that held a block starts its next grip, and imagination looks through the carry. On worlds
    never seen this added +0.049 on picking and +0.022 on pushing (`docs/OBS.md` 5.250–5.263).
- **How practice works:** after its life, MU retries the training-space worlds it failed, with frustration warming
  its thinking at each retry. Every try is written once into its memory of grips, valued half by how high the block
  rose and how long it stayed up, and half by how far it carried the task as the benchmark scores it (its fractional
  success at the end). That score also decides which worlds are tried again. So practice learns from the task's
  score, though it changes no weights and never reads the benchmark's reward. One session of 12 rounds is enough; a
  second adds nothing. The children that learned their own grips gain on picking (+0.036) but lose on pushing
  (−0.038), a cost being traced
  (`docs/OBS.md` 5.267–5.268).
- **Lifting toward the goal** (ADR-E84; `docs/OBS.md` 5.271–5.276): every lift used to drift about 10 cm sideways
  (one finger outpushing the other), so heavy blocks ran out of time. A lift toward a goal held in the air now guides
  the block toward it: picking +0.044 [+0.026, +0.062] on the development worlds, 5 of 5 lives (0.643 → 0.687), heavy
  blocks +0.20.
- **A judge of grips, learned per task from MU's own tries** (ADR-E87, under review; `docs/OBS.md` 5.280–5.287;
  development and fresh worlds, not declared):
  - MU's imagination could not foresee a lift. Taught by "grasping play" (its own hand trying random grips), it can,
    yet it still chose among MU's own candidate grips little better than chance. With MU's present body a grip's
    outcome is chaotic: a 0.1% change of squeeze moves pick-and-place's success by ±0.13.
  - Some kinds of grip still work better. Each life tries its candidates in copies of training worlds, and a judge
    built from those tries chooses. Without the judge, with every task practising itself, pick-and-place scores
    0.355 [0.333, 0.377] on the development worlds (`docs/OBS.md` 5.279, 5.292): below the 0.400 that the best
    published agent chosen per protocol averages over all 12 protocols, and at best level with the best single agent,
    SAC, at 0.376. With the judge too, on fresh worlds, against the configuration before (no judge; practice only in
    picking and pushing): pick-and-place 0.235 → 0.430 (+0.195 [+0.153, +0.235]), picking 0.684 → 0.737 (+0.053
    [+0.018, +0.088]), pushing −0.013 [−0.031, +0.006], stacking2 +0.012.
  - **This is per-task tuning, not understanding, so it stays out of the headline.** The judge is keyed by the task's
    name and graded by the benchmark's own score (its fractional success). A judge that cannot see the scene does as
    well, and one learned from the other tasks gains nothing (`docs/OBS.md` 5.287, 5.288). Pick-and-place is finished
    in 26% of worlds, stacking2 in 6–8%.
  - The idea's own parts pay where MU must learn how to move, and hardly at all where it is handed the skill. Making
    them carry the result is the open work.
- **The biggest loss found: once a first try fails, MU almost never recovers** (`docs/OBS.md` 5.289). Worlds needing more
  than one attempt finish 11% of the time in picking and 3% in pick-and-place, against 83% and 45% for one attempt. On a
  retry its hand knocks the block away (6.5 cm against 0.2), and it finds no grip at all past a wall. Both are wrong rules
  of ours. The fix is coded and pre-registered, not yet tested.
- **Not yet mastered:** on fresh training-space worlds MU succeeds in 54% of picking and 41% of pushing after
  practice. Pushing's remaining misses there are blocks placed but turned. A turn that leads the fingers as a carry
  does turns a held block 80–86% of the way and gains on turned goals (P10 +0.08, P11 +0.07). It costs where goals
  are not turned, and in picking, so it is not adopted (`docs/OBS.md` 5.266, 5.269).
- **With grips MU learns itself,** the body's grip control adds +0.105 on pushing and +0.092 on picking. On a fresh
  lockbox, pushing reaches 0.716, level with SAC (`docs/OBS.md` 5.247, 5.249).
- **An earlier number withdrawn:** 0.892 on pushing came from an earlier mind whose play saw the held-out physics and
  whose test worlds were also its development worlds (ADR-E75).

**What holds there:**
- A child taught by a grown parent beats that parent: +0.068 [+0.047, +0.090], 4 of 5 lives.
- With grips MU learns itself, the gut buys +0.163 [+0.131, +0.193], 5 of 5 lives. The parent's showing how adds
  little (+0.015).
- Learning what each part of a grip does fixed the grip learner: pushing 0.437 → 0.583 on the development worlds
  (+0.147, 4 of 4 lives; `docs/OBS.md` 5.227–5.231).

**What failed:**
- The first pre-registered headline: learned grips on a lockbox at the published best (0.804). They scored 0.467, then
  0.528 with the better grip learner.
- Designed rules for fine control: turning a held block to its goal's yaw, and placing it within 4 mm
  (`docs/OBS.md` 5.234–5.237).

### Emotion grown from a body (MU v4, an earlier version)

**Not in the later minds.** The CausalWorld minds above and the Meta-World mind below do not run this emotion
(`docs/OBS.md` 5.288, 5.292). On CausalWorld they feel more simply:
- frustration rises with each drop and each 40 steps without progress, and warms the next thought;
- the gut holds 20,000 felt instances (how its tries went and, more weakly, what imagination concluded). It scores
  each candidate grip by how grips like it felt, a bad feeling weighing ten times a good one, and when the usual
  grips feel bad it warms thought too.

**The body.** MU v4's body can be lost:
- energy, spent by effort and by thinking, and restored by task success;
- wear on the fingertips;
- death.

**The emotion.** A small recurrent network (a 64-unit GRU giving an 8-number feeling, with fast and slow parts). It
is trained only to forecast the robot's own body: its drive 10, 50 and 250 steps ahead, wear, and death. It uses no
reward and no emotion labels.

**What the feeling does.** Every 10 steps it chooses MU's mental acts:
- how deeply to imagine;
- how cautiously to act;
- whether to keep its grip;
- whether to call its parent;
- whether to let go and start again.

**The parent** hears only a one-bit call and the robot's age. It feeds, soothes or guides, and weans the robot as
care grows costlier with age.

In the first full test (one generation, 256 robots per task, then CausalWorld's protocols):

- **It forecasts.** The feeling predicts the body's future beyond its present state (partial correlation 0.41).
- **It drives behaviour.**
  - Moving the feeling toward "bad" makes MU call for help (78% of decisions, against 14%) and think hard more often.
  - Moving it toward "good" makes MU cautious (71%, against 3%) and keep its grip (94%, against 21%).
- **It is used.** On the five protocols tested, each of these lowers pushing success by 0.04–0.05, with 95% intervals
  above zero:
  - freezing the feeling at its average;
  - switching memory off;
  - cutting emotion's link to memory.
- **It is thrifty, not yet better.** With emotion choosing how much to think, MU pushes 0.813 using 46% of the default
  imagination, against 0.837 with fixed default settings. The loss is concentrated in unfamiliar worlds, where it
  thought least. For the next run, MU also feels how settled its own plan is, so that it can learn to think harder
  where thinking still pays.

### Meta-World: the new mind's first steps

![MU finds a hidden goal by feel, then goes to it without reward](figures/metaworld/mu_goals_from_feel.gif)

*The new MU (`Step 1/math/19_thinking_with_feeling.md`) on a second robot, the Sawyer arm of
[Meta-World](https://github.com/Farama-Foundation/Metaworld), with the goal hidden as in Meta-World's meta-learning
benchmarks. In its adaptation episodes MU feels the reward and compares moments that differ in one thing only, so it
learns where the goal is and what it is about. Its belief is the red cross. Then, with no reward, it goes there. The green
dot is the true goal, shown to the reader, never to MU.*

- **One mind, no task-specific parts.**
  - Thought experiments see what each thing does and imagine the goal's situation (on a shelf, in a hole, behind a
    wall).
  - Stories from reward-free play are recalled by that structure.
  - A gut feeling marks an approach that got stuck.
  - A small set of verbs (press, carry, carry over).
  - **Insight.** A success MU did not understand becomes a puzzle. It tests the possible causes one adaptation
    episode at a time: the same try again, each thing it moved at its place, all of them together. It acts only on
    an explanation that made the success come back, and doubts one that later fails (disappointment). Where it
    confirmed why it had succeeded, it succeeded in 223 of 225 evaluation episodes (`docs/OBS.md` 5.176).
- **So far** (Meta-World's own success; goal hidden by its meta-test protocol: ten adaptation episodes with the reward,
  then evaluation episodes without):
  - ML45's 45 training tasks, after reward-free play in their scenes: 0.84 of evaluation episodes (0.78 with the goal
    visible);
  - ten of them never played in, set aside before development, after play and practice in the other 35: about
    0.56–0.62 with nothing from the simulator at test time but MU's senses. MU sees through its own learned models
    and a depth view of the scene (rays cast down in the simulator: what an ideal depth camera gives, heights only),
    feels by touch (MuJoCo's contact forces; MuJoCo also says which thing each finger touches, which a real touch
    sensor would not), and experiments only in the benchmark's own steps. Until 2026-10-22 the exploration of
    free things still used imagined resting places from a copy of the simulator, and those runs scored 0.65–0.71
    (`docs/OBS.md` 5.181). MU plays hot and cold warmest first,
    the way a person does, so rewards that come in stages no longer mislead it; and when it misses, it searches near
    its belief and learns from how each evaluation episode ends (`docs/OBS.md` 5.170–5.172). With insight: +0.038
    [+0.010, +0.070] over 200 goals (`docs/OBS.md` 5.176).
  - What each part buys there, over five lives each with its own play and practice, removed one at a time
    (paired 95% CIs; `docs/OBS.md` 5.184):
    - in every life: play +0.081 [+0.049, +0.113], practice +0.076 [+0.050, +0.103], insight +0.025 [+0.014,
      +0.037], disappointment +0.022 [+0.014, +0.032];
    - not shown: the gut's felt values +0.003, isomorphic thinking +0.003. Their earlier single-life effects did
      not replicate; one life against one swings by ±0.1.
    - The MU jump (stuck, MU re-describes what the goal is) +0.018 [−0.011, +0.046]: disassemble 0.70 → 0.93 and
      pick-place-wall 0.41 → 0.63, but handle-pull-side 0.70 → 0.43 (an impasse that was not real). A felt sense
      of "done", named by the parent, as a brake on it: +0.005, trading the two (`docs/OBS.md` 5.191).
  - **With motor skills learned in play** (how each verb is done, babbled and refined, felt into the gut by its
    contact events; `docs/OBS.md` 5.190–5.201), over ten lives with honest training:
    - **the gut pays when it chooses how:** lesioned, MU loses 0.053 [0.030, 0.076], in 8 of 10 lives (the same
      lesion cost 0.003 with designed verbs);
    - **the parent pays when it shows how:** a child with a third of the play, taught by a grown mind (its
      stories, felt instances and felt ways), gains 0.081 [0.059, 0.104] in 9 of 10 lives. It also beats a
      child with three times its play (+0.052);
    - learned motor skills come within about 0.03 of the designed verbs on the development split, and are much
      better where an unusual way is needed (a button behind a wall: 272 against 125 of 300);
    - isomorphic thinking still buys nothing measurable: neither recalling stories by structure (−0.024), nor
      re-describing by analogy when stuck, nor guessing the goal by analogy from the start (−0.043; `docs/OBS.md`
      5.191).
  - **Nothing from the simulator in training:** play and practice experiment for real from the benchmark's resets,
    and each life sees through models trained on its own experience (no model pair chosen). MU now feels what each
    thing is while acting (a drawer is felt to slide one way when pulled) instead of running experiments where its
    models are unsure. With the designed verbs this scores 0.617 against the old pipeline's 0.618 over ten paired lives (−0.001
    [−0.021, +0.019]: non-inferior, the gate fixed in advance; `docs/OBS.md` 5.193–5.203). The parent's effect comes
    through how to move: with designed verbs a parent buys nothing (−0.004).
- **What each part buys in the whole MU, with the repeat** (development split, ten lives, each part removed in turn;
  `docs/OBS.md` 5.224):
  - the gut +0.060 [+0.038, +0.082] (8 of 10 lives);
  - the parent +0.060 [+0.039, +0.081] (9 of 10);
  - the MU jump +0.029 [+0.013, +0.044] (8 of 10);
  - insight adds nothing when every episode starts alike (the repeat brings a success back), and pays when the
    world is moved (below).
- **Generations** (ten lineages, each child with a third of its parent's play; `docs/OBS.md` 5.226):
  - a child taught by a grown parent surpasses it: 0.785 against 0.735 (+0.050 [+0.028, +0.072], 8 of 10 lives);
  - the gain is not carried on: its own child falls back to 0.729, and the fourth generation holds the founder's
    level (0.754);
  - passing stories on at full weight (a ratchet) changes nothing (−0.001 at the fourth generation). A parent
    shows its *own* ways of moving, and a scarce child's are less refined: the next thing to test.
- **Isomorphic thinking pays** (`docs/OBS.md` 5.221–5.222).
  - When two successes in different tasks share a relational structure ("the goal stood behind the wall, at some
    height"), MU forms a schema.
  - When stuck in a new task, it tests the places the schema binds; what works, it keeps.
  - On the development split: +0.032 [+0.022, +0.042] over no schemas *and* over as many random places, ten of ten
    lives.
  - On ML45's never-seen test tasks (a declared measurement, with the repeat): **0.817 [0.792, 0.835]**, +0.068 in five
    of five lives. Box-close rose from 7 to 37 of 150. Without the repeat it scores 0.504, and schemas add +0.012
    [−0.028, +0.052].
- **Looking for another hold when the first ones fail** (`docs/OBS.md` 5.240–5.251). Box-close's lid can only be held
  by its handle, well above where the lid is seen. The Sawyer now looks higher for a hold only once holding low has
  failed on a thing in the task. ML45 (a declared measurement, with the repeat): **0.847**, +0.033 [+0.001, +0.068]
  over the same minds without looking higher; the development split unchanged (−0.003). Without the repeat it scores
  0.587 (MU's own way from the same adaptation; `Step 1/results/box_e/boxe/ml45`).
- **Insight is understanding, not memory** (`docs/OBS.md` 5.220). Where the things are moved before evaluation (the goal
  kept), insight pays in nine of ten lives (+0.011 with the repeat, +0.037 without). Where the world starts the same, the
  repeat does its job.
- **ML10, the same mind on Meta-World's other split:** 0.889 over five lives (`docs/OBS.md` 5.216).
- **ML45's five never-seen test tasks, doing again what felt best: 0.749 [0.724, 0.773] over five lives** (honest
  training; learned motor skills; taught by a parent; declared before the run; `docs/OBS.md` 5.213–5.214). MU meets
  success in most adaptation episodes but used to keep it far less often. Now, in evaluation, it first repeats the
  adaptation episode that felt best (Piaget's circular reaction): the same motions again. That works because every
  episode of a goal starts the same way and Meta-World's physics is exact (`docs/OBS.md` 5.213). If that does not
  work, it acts as before. That buys +0.257 on ML45 (0.492 → 0.749) and +0.177 on the development split (0.814
  against 0.636, ten of ten lives). Per task: door-lock 1.00, door-unlock 0.99, hand-insert 0.99, bin-picking 0.73,
  box-close 0.05. With each free thing moved 5 cm before every evaluation episode (the goal kept), ML45 falls to
  0.560, and to 0.455 without the repeat (`docs/OBS.md` 5.220).
- **Against our re-runs of the published meta-RL agents, every goal counted, both with the repeat** (`docs/OBS.md`
  5.215, 5.223–5.225). RL² and MAML-TRPO were re-trained with Meta-World+'s own code (three seeds each, 23M steps,
  evaluated once at 22.5M, where an earlier RL² run peaked), and every goal's three evaluation episodes were counted,
  as MU's are:

  | ML45 test tasks | own way | with the repeat | Meta-World's own count | met success in adaptation |
  |---|---|---|---|---|
  | **MU** | 0.492 | **0.749** | | **0.77** |
  | MAML-TRPO | 0.098 | 0.427 | 0.240 | 0.43 |
  | RL² | 0.049 | 0.313 | 0.213 | 0.31 |

  - **MU leads with the repeat by +0.323 [+0.257, +0.387] over MAML-TRPO and +0.436 [+0.372, +0.498] over RL²**
    (with schemas: +0.391 and +0.504).
  - **Meta-World's own evaluation overstates them 2.4- and 4.3-fold.** It counts each task's first three episodes
    to end, and successes end first. Counted that way, RL²'s second seed scores 0.387, as published (36.8%);
    per goal, 0.089.
  - With the repeat, a baseline succeeds almost exactly where its adaptation once did. MU's lead is in what it
    finds while adapting: success in 77% of goals, against 43% and 31%.
- **ML45's five never-seen test tasks with honest training** (nothing from the simulator in play, practice or test but MU's senses, as above;
  each life's own models; measured once, as declared in advance; `docs/OBS.md` 5.198–5.199), five lives each:
  designed verbs **0.577**; a child with learned motor skills taught by a parent **0.505** (+0.065 [0.013, 0.117]
  over the same child alone); box-close above zero for the first time (with learned motor skills). Re-run with
  Meta-World+'s own code, RL² reaches 0.387 (their paper: 36.8%); MAML-TRPO is reported at 32.4%.
- **ML45 with play and practice in a copy of the simulator** (the earlier pipeline): **0.633 over five lives**
  (0.593–0.653), each with its own play and practice (`docs/OBS.md` 5.184).
  Insight buys +0.143 [+0.101, +0.188] there, in every life. Published meta-RL reaches about 0.40 after 50–400
  million steps; MU played and practised for about 250,000 per life. Earlier single-life runs: 0.50, 0.52 and 0.633
  (`docs/OBS.md` 5.173, 5.178, 5.181). Box-close is still 0 in every life.
- **Not yet a paper claim.**
  - The results above with 0.626 and 0.633 still use play and practice in a copy of the simulator (training time
    only); the honest pipeline is being fixed (`docs/OBS.md` 5.193).
  - ML45's five test tasks have been measured on 14 occasions (`docs/OBS.md` 5.161, 5.173 twice, 5.178, 5.181, 5.184,
    5.199, 5.214, 5.220, 5.222, 5.241, 5.245, 5.248, 5.251), and every run is reported. Not every run waited for a gate
    on the development split (`docs/OBS.md` 5.198, 5.245, 5.248). Box-close's test traces and its lid's geometry shaped
    the rule behind 0.847 (`docs/OBS.md` 5.240, 5.245; ADR-E79), so these tasks are never played by MU but no longer
    unseen by us. The paper's number will come from one final declared run on goals never drawn (ADR-E78).
  - Learned motor skills now match the designed verbs (`docs/OBS.md` 5.192); the headline still uses the designed
    ones.
  - Published meta-RL methods report about 30–40% on ML45's test tasks (Meta-World+ 2025: MAML 32.4%, RL² 36.8%,
    10 seeds), counted by Meta-World's own evaluation, which overstates per-goal success (`docs/OBS.md` 5.215, 5.223).
  - Tools and some precise placements still fail (`docs/OBS.md` 5.160–5.164).

| the MU jump: stuck, it re-describes the goal | insight: a lucky success, explained by experiment |
|---|---|
| ![The MU jump on disassemble](figures/metaworld/mu_now_jump.gif) | ![Insight on pick-place-wall](figures/metaworld/mu_now_insight.gif) |

*MU as it is now: the goal hidden by the meta-test protocol, nothing from the simulator at test time but MU's senses
(depth and touch, read from MuJoCo). The green cross
is the true goal (shown to the reader, never to MU); the red cross is where the reward MU felt says the goal is (once
insight confirms a cause, MU acts on that instead). Left: stuck for five adaptation episodes on disassemble, MU
re-describes the goal ("higher than I believed") and succeeds in that episode and in every episode after, the three
evaluation episodes included. Right: a success felt by luck; the same try again is refuted, the puck put where it was
is confirmed; evaluation succeeds.*

![ML45's never-seen test tasks](figures/metaworld/mu_now_ml45.gif)

*ML45's five test tasks, never played or practised: goal 0 of each, the first evaluation episode after ten adaptation
episodes (one life; none chosen, failures shown). Over five lives: 0.633 (`docs/OBS.md` 5.184).*

| thought experiments | five ML10 test tasks, never played (goal visible) |
|---|---|
| ![MU's thought experiments](figures/metaworld/mu_thought_experiments.gif) | ![ML10's test tasks](figures/metaworld/mu_ml10_transfer.gif) |

*Left: ten imagined pushes and a lift on a drawer and on a lever, the scene restored after each, and what MU
concludes. Right: ML10's five test tasks, first episodes, by a mind that played only in ML10's training scenes. The ten
MT10 tasks: [`figures/metaworld/mu_mt10.gif`](figures/metaworld/mu_mt10.gif).*

## How MU works

- **Body-and-world model.** An ensemble of networks predicts how the fingers and the cube move. An 8-number felt
  context adapts online to the physics of the moment.
- **Imagination.** Plans are sampled and refined (the cross-entropy method) over hand-like motor synergies: move,
  twist, squeeze, and grip. Each plan is scored by its predicted progress toward the goal and, in MU v4,
  by what it would do to the body.
- **Emotion and the body.** In MU v4, as above: a learned forecast of the body that sets the mind's own settings.
  The later minds use frustration and the gut instead.
- **Memory.** One-shot records of what each touch did, grouped into felt kinds of object. Emotion sets how far memory
  is trusted after a surprise.
- **Parent and generations.** A first parent raises generation 0. In the next stage, a grown MU becomes the parent
  of the next generation, watching its child, answering its calls, and guiding its hand.

## Earlier milestone: a grid world

The same ideas were first tested in a grid world. There a child agent can starve, be hurt and die, and a parent
hears only its cry, never its body.

| infancy: the child cries, the parent tends | one child's life: the world, its learned affect and body |
|---|---|
| ![infancy](figures/e42/infancy_crying.gif) | ![a life](figures/rollout_env187.gif) |

## Repository

- [`IDEA.md`](IDEA.md): the idea in full, down to the technical detail.
- [`docs/`](docs/):
  - `ADR.md`: decisions and why;
  - `FDR.md`: requirements and pre-registered criteria;
  - `OBS.md`: every run and result;
  - `BENCHMARK.md` and `REFERENCES.md`.
- [`Step 1/step1/external/`](Step%201/step1/external/): MU on CausalWorld.
  - `cw_mu2.py`: the body-and-world model and imagination.
  - `cw_mu4.py`: body, emotion, memory, and the parent.
  - `cw_server.py` and `cw_client.py`: hundreds of CausalWorld simulators in parallel.
- [`Step 1/step1/external/`](Step%201/step1/external/): the new MU on Meta-World.
  - `mw_pool.py` and `mw_objects.py`: the Sawyer's senses and body schema;
  - `mw_probe.py`: thought experiments;
  - `mw_grammar.py`: the verbs;
  - `mw_mind.py`: play, stories, the gut, and acting;
  - `mw_feel.py`: finding a hidden goal from the reward.
- [`Step 1/scripts/`](Step%201/scripts/): lives, protocol tests, reports, rollout videos and run queues.
- [`Step 1/math/`](Step%201/math/): derivations written before the code.

## Running

- **Setup.** CausalWorld needs Python 3.8 (`Step 1/scripts/check_causalworld.sh` sets it up). MU itself runs on
  PyTorch with a GPU.
- **Experiments** run on a rented GPU machine. `bash "Step 1/scripts/launch_cw5.sh" <ip> <port>` copies the code,
  runs a smoke test and the next stage, and streams results to Weights & Biases.
- **Unit checks** run on a laptop in minutes: `cd "Step 1" && PYTHONPATH=. python scripts/check_mu4.py`.
- **Meta-World** needs `metaworld` 3.1.1 with its MuJoCo 3.3.0, in its own environment:
  `cd "Step 1" && PYTHONPATH=. <env>/bin/python scripts/check_mw_mind.py` (under a minute).
  `scripts/fig_mw_mind.py` makes the GIFs.
