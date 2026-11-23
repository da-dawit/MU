# ICML 2027 plan — MU: a robot mind that learns manipulation by analogy, felt memory and emotion

Written 2026-10-20 (ADR-E58). MU is Dawit Chun's idea. Companions: `Step 1/math/18_mu_thinks.md` (the design and
its pre-registered tests), ADR-E55–E58, `docs/BENCHMARK.md` (the rules), OBS 5.151–5.156 (the evidence so far).
Every published number below was read from its primary source on 2026-10-20 (§12). Numbers we computed ourselves from
released data say so. Check each against the source again before it goes into the paper.

**Update 2026-11-23 (ADR-E88, proposed; `docs/MU_F_PLAN.md`).**
- A design panel proposes rebuilding MU on one learned forecast of its own felt future (MU-F). The ICML headline
  would move to OGBench's cubes and puzzle under the official protocol; CausalWorld and ML45 would go to NeurIPS.
- Until Dawit decides, this plan stands. Its OGBench section is out of date, though:
  - with the standard play data, value-based RL now reaches 23 on cube-triple and 4 on cube-quadruple;
  - compositional planners report 75 and 82 (OBS 5.293).
- So the abstract's "near zero" holds only for flat value-based methods on four cubes (at most 4). On three cubes they
  reach 23.

---

## 0. The claim, and the bar it has to clear

**The abstract we want to be able to write.** Each bracket is a result of §2; nothing goes in that the runs do not
show.

> MU learns manipulation in ways modelled on how people learn: from a handful of its own felt experiences, by
> seeing a new situation as
> the same pattern as a known one, by imagining a few candidate actions in a learned model of objects and of its own
> hand, and by letting a learned feeling decide how hard to think, how boldly to act and when to start over. With
> 0.31M learned weights per robot (its memories counted in §1), one configuration and three robots, MU [solves
> Meta-World's never-seen test tasks in 10
> tries at X%, where meta-RL reaches about 40% after 50M–400M steps], [matches state-of-the-art RL on Meta-World and
> CausalWorld with a small fraction of their experience], [composes three and four objects from play where offline
> goal-conditioned RL scores near zero], and shows five signatures of human physical understanding:
> - surprise at impossible events;
> - a weight anticipated after one lift;
> - knowing when it will fail;
> - transfer from two compared cases;
> - new problems solved in a few tries.

**What "like a human" can mean in an ICML paper.** Not "completely", and not "as well as a person": reviewers reject
unfalsifiable claims, and IDEA.md already says the aim is understanding *human-like in kind, shown step by step*.
Here it means signatures taken from the human literature, each a pre-registered test with a control and a threshold
(H5–H6). That is stronger than a slogan, because each one can fail.

**Three outcomes, and what each is worth:**

| tier | what holds | likely outcome |
|---|---|---|
| A | H2 (ML45 ≥ 60%) and at least two of H1, H3, H4, with the battery (H5–H6) | a strong paper with a real chance at an oral or spotlight |
| B | H2 or H4, plus H1 and the battery | a solid ICML submission |
| C | H1 and the battery only | a workshop paper now, and NeurIPS with Meta-World |

**Where we stand (2026-11-03, update: the felt judge, ADR-E87).** The judge's development numbers below are per-task tuning, under review (OBS 5.287).

| | now | needed |
|---|---|---|
| CausalWorld pushing (12 protocols) | **0.882** [0.874, 0.890] declared, lockbox 350–399, after practice (ADR-E81); oracle 0.804, SAC 0.723 (OBS 5.270) | hold it in the final run |
| CausalWorld picking | **0.644** [0.630, 0.657] declared, lockbox 350–399: above PPO 0.614 and the oracle 0.626. On development worlds 0.704 [0.683, 0.725] with the guided lift and practice in every task (PV2, OBS 5.279), and 0.749 with the felt judge too (OBS 5.284) | the final declared run on a fresh lockbox (ADR-E78); the judge's configuration is suspended until Dawit decides (ADR-E87) |
| CausalWorld pick-and-place | **0.355** [0.333, 0.377] (development, PV2: every task practises itself, no judge; from 0.253; OBS 5.279, 5.292). With the felt judge 0.451 (OBS 5.284), and 0.430 on fresh worlds (OBS 5.286), but the judge is keyed by the task's name and graded by the benchmark's score: per-task tuning, which §4's rule 3 excludes (ADR-E87 review, OBS 5.287) | ≥ 0.40: not met without the judge. The judge's configuration is suspended until Dawit decides (ADR-E87). Published best over all 12 protocols: 0.400 (best agent per protocol), SAC 0.376; the 0.751 quoted before is the per-protocol best over P0–P4 only (OBS 5.292) |
| CausalWorld stacking2 | 0.219 [0.203, 0.237] (development, PV2: every task practises itself, no judge; OBS 5.279, 5.293); 0.233 with the felt judge (OBS 5.284), which finds little here (OBS 5.282) | ≥ 0.33 |
| Meta-World ML45 test | **0.847** declared (with the repeat, schemas and looking higher; MAML-TRPO 0.427, RL² 0.313 counted the same way, in our three-seed re-runs evaluated at 22.5M steps; Meta-World+ publishes 32.4 and 36.8 by its own count). The repeat replays the adaptation episode that felt best, so it needs every episode of a goal to start the same way. Without it this configuration scores 0.587 (`Step 1/results/box_e/boxe/ml45`); the earlier declared headline, 0.749, scores 0.492 without it, and 0.560 with it when free things are moved 5 cm (OBS 5.214, 5.220). The five test tasks were measured on 14 occasions, and box-close's test traces shaped looking higher (OBS 5.240, 5.245): they are no longer unseen by us | port "practise what fails" (ADR-E81) and test it (ADR-E82) |
| OGBench cubes | not started; the proposed headline of ADR-E88 (MU-F) | H4 is out of date (OBS 5.293). ADR-E88's tier A: triple ≥ 85 and quadruple ≥ max(re-run C-MCTD, 82) + 8, under the official 1000-step protocol |
| Understanding battery | not re-run since 2026-10-16 | H5, in the final run |
| Rule | every change checked on every benchmark before adoption (ADR-E82, proposed) | |

**Where we stood (2026-10-20).**

| | now | needed |
|---|---|---|
| CausalWorld pushing (12 protocols) | **0.800** = the published oracle (best of 9 per protocol) 0.804; above every single agent (SAC 0.723) | hold it |
| CausalWorld picking | 0.383 (above the oracle on P6, P8, P10, P11) | ≥ the best agent's 0.614 |
| CausalWorld pick-and-place (P0–P4) | 0.184 | ≥ 0.40 |
| CausalWorld stacking2 | 0.090 | ≥ 0.33 |
| Meta-World | the whole mind runs, with oracle thought experiments and visible goals (OBS 5.160): MT10 39/40; ML10's five test tasks, never played, 18/20 (first episodes 4/5). Goal hidden, by the meta-test protocol, ten goals each, on ten never-played ML45 training tasks: 0.65–0.68 with nothing from the simulator at test time (learned models, touch, experiments in the benchmark's own steps; OBS 5.172), 0.71 with the simulator's help, 0.57 before warmest-first hot and cold and the near-miss search. **ML45 test, honest, five lives: 0.633 (0.593–0.653); insight +0.143 [+0.101, +0.188] in 5 of 5 lives; the best published ≈ 0.40** (OBS 5.184). Development split, five lives per arm: play +0.081, practice +0.076, insight +0.025, disappointment +0.022 (all lives); the gut +0.003 and isomorphic thinking +0.003 not shown (single-life effects did not replicate); the MU jump +0.018 n.s. (OBS 5.184). Learned models stand in for the oracle without loss (OBS 5.168). Not comparable yet | learned models in place of the oracle, goals from feel; analogy must beat the best single verb on held-out tasks (it does not yet: OBS 5.161, ML45 test 12/20, first choice 0.25 vs 0.35); H2 (ML45 ≥ 60%), H3 (≥ 67.6% with ≤ 25k steps a task) |
| OGBench cubes | not started | H4 (three cubes ≥ 30%) |
| Emotion in MU-3 | built and checked (ADR-E57), not yet run | E1-MU3 |
| Understanding battery | U5 and two violation-of-expectation probes done (OBS 5.152) | H5 |
| Learned parameters | **589,335** (world model 198k, hand model 110k, emotion committee 280k). The committee is in no declared configuration, and the memories that run were left out (§1, item 5) | < 1M |

**Honest reading.**
- Today one benchmark task is at the state of the art, and that is tier C.
- Tier A needs H2, which needs Meta-World built and working within about seven weeks.
- The plan is ordered so that every week either moves a result or tells us early that it will not happen (§8 gates,
  §11 fallbacks).

---

## 1. What is new, in machine-learning terms

1. **A third way to choose actions.** Not a policy trained on reward (model-free RL), and not thousands of rollouts in
   a big latent model (Dreamer, TD-MPC): **analogy proposes, imagination tests, emotion steers, memory keeps.**
   - A few candidate plans come from one-shot episodic memory by structure mapping: a felt grip's essence (two
     fingers on opposite faces) is mapped onto any block, and which finger plays which role may slip.
   - Each candidate is imagined in a small object-centric world model and a learned model of the hand.
   - The best is acted as a sentence of contact events (touch, squeeze, lift-off, carry, touch-down, release).
   Closest prior work:
   - sample-simulate-update (SSUP; Allen et al. 2020 [S8]) does this with the true simulator and hand-made object
     priors; MU does it with learned models and felt memory, on robots;
   - Robo-ABC [S40] retrieves similar objects and maps contact points, but without outcomes felt, imagination or
     emotion.
2. **Emotion as learned allostasis that controls thinking.**
   - A recurrent feeling is trained only to forecast the body (energy, wear, death).
   - Its forecasts choose six mental acts: how much to think, how boldly to act, how strongly to remember, whether to
     persist, whether to ask, whether to start over.
   - It departs from habit only on sure evidence (safe policy improvement).
   This is meta-control learned by forecasting the body, with no reward term, and it is tested with lesions. Task
   success still reaches it as food: the body is fed by the task's fractional success, at a rate set for each task by
   one rule (ADR-E57). It ran only in MU v4, whose safe version bought +0.063 [+0.036, +0.090] on fresh pushing worlds
   (OBS 5.152). No declared configuration runs it: they use frustration (raised by each drop and each 40 steps without
   progress) and the gut (OBS 5.292).
3. **Learning from a handful of experiences.** Memory is episodes written once, recalled by structure, and corrected
   by feel within a single attempt: the squeeze a slip needed, the weight a lift revealed, a bad gut for a grip that
   dropped.
4. **Cognitive-science tests as machine-learning benchmarks**, pre-registered with dated commits and run on standard
   robot simulators:
   - violation of expectation;
   - counterfactuals;
   - hidden causes;
   - metacognitive sensitivity (meta-d′);
   - appraisal signatures.
5. **Small.** 0.31M learned weights per robot: the world model 198,460 and the hand model 110,409, the same on the
   TriFinger and the Sawyer. The memories it runs are counted beside them. On the TriFinger, weights and memories
   together hold 0.59–0.60M numbers in each of the five declared lives (the gut's 20,000 felt instances are 240,000
   of them), 0.71–0.72M with the felt judge (1,440–1,536 tries a task) and 0.74–0.75M with learned grips (a
   motor gut of 3,183–3,464 tries). The Sawyer's memories are not yet counted. The 0.59M counted before held an
   emotion committee (280,466 weights) that no declared configuration runs. The strong baselines are all larger:
   - XQC ≈ 1.1M (derived);
   - FlashSAC ≈ 2.5M;
   - MR.Q 4.1M;
   - SimbaV2 and BRO ≈ 5M;
   - TD-MPC2 5.39M (317M multi-task);
   - DreamerV3 ≈ 20M on Meta-World;
   - WIMLE ≈ 22M (derived);
   - BRC ≈ 256M on Meta-World
   ([TD-MPC2], [SimbaV2], [BRO], [BRC], [MR.Q], [XQC], [FlashSAC], [WIMLE]).

**What is innate, stated plainly in the paper:**
- core knowledge of objects: solids, support, carrying over what is in the way;
- the contact-event grammar of manipulation (Johansson & Flanagan 2009), shared by every task and every robot;
- the event detectors and the reflexes humans are born with: grasp, grip-load coupling, the slip reflex;
- the knobs emotion turns.

**What is learned or felt:**
- the world model and the hand model;
- the grips, with their squeezes, heights and rates (from felt lifts);
- each object's weight (from feel);
- when to turn each knob (emotion);
- what worked (memory).

The paper's thesis in one line: **innate structure of the kind infants have, plus little learned machinery, beats
scale.**

---

## 2. The headline results (H1–H6)

Each has an exact protocol, the numbers to beat, a metric, statistics and a gate. All MU runs on a robot use **one
configuration** for every task (TriFinger in CausalWorld, the Sawyer in Meta-World, the UR5e in OGBench). One
configuration across the robots is not yet met: the CausalWorld and Meta-World minds are separate, each with its own
switches (ADR-E83; OBS 5.292).

**Only standard benchmarks made by others, with their own protocols.** That means CausalWorld, Meta-World (with ML10 and
ML45) and OGBench (Dawit, 2026-10-20). Our toy world is for unit checks of the code only. MU's own signatures
(math/19 F1–F5) are measured inside these same benchmarks.

### H1 — CausalWorld: transfer across physics with no weights trained on the task

- **Protocol.** The benchmark's own evaluation protocols: twelve per task (stacking2 eleven; its code P4–P11 are its
  paper P3–P10).
  - P0: the default world.
  - P1–P3: the block's mass (space A, then B) and its size.
  - P4–P6: block pose, goal pose, both (B).
  - P7–P9: those combined with mass (A, then B), then with floor friction (B).
  - P10–P11: every factor, in space A or B.
  Each task runs for its own episode length: pushing and picking 10 s, pick-and-place and stacking2 20 s. The metric
  is the last step's fractional success (goal-volume overlap).
- **Worlds.** 50 per protocol per seed, so 250 per protocol over 5 seeds. We used 20 so far. A task's mean over 600
  worlds is good to about ±0.03. The published agents were scored on 200 episodes per protocol, averaged over 5
  seeds [S6].
- **Baselines.** The nine published agents: PPO, SAC, TD3 × three curricula (Ahmed et al., ICLR 2021, Fig. 10;
  vector-extracted in `results/external/causalworld_fig10_bar_values.csv`) [S6, S7].
  - Each was trained per task with a hand-designed dense reward (there was no success with sparse reward).
  - PPO trained for 100M timesteps; SAC and TD3 for 10M.
  - The curricula: 0 changes nothing; 1 draws a new goal pose from space A each episode; 2 intervenes on every
    variable from space A each episode.
- **MU's experience:**
  - about 0.64M transitions of reward-free play per benchmark task (3.5M over seven tasks, shared by one world model);
  - plus its life, about 0.1–0.2M steps per task;
  - plus practice (ADR-E81): 12 rounds of 32 training-space worlds a task, about 0.1–0.2M steps;
  - and no weights trained on the task. Its memory does learn from the task, by one rule for every task: a life's
    tries are valued by progress toward the task's goal, and practice values each try half by the benchmark's own
    score, its fractional success.
  That is **about 10% of SAC's experience and about 1% of PPO's, with no per-task reward shaping**. Today's pushing
  result (0.800 vs SAC's 0.723) already stands on that footing.
- **Control rate.** The official script runs the agents at about 83 Hz (skip_frame 3) [S7]. MU acts at 25 Hz
  (skip_frame 10), over the same episode duration. MU makes fewer decisions, which is no advantage.
- **MU's runs.** 5 seeds, each an independent pipeline: play, world and hand models, life, test.
- **Metric.** Mean per protocol, IQM over protocols × seeds, and the probability of improvement over the best single
  agent (rliable).
- **Target.**
  - At least the best single agent on each task's mean.
  - At least the oracle, pooled over the space-B protocols (P2, P6, P8, P9, P11), where trained agents fall apart.
- **Gate G1** (2026-11-09, at 20 worlds): picking ≥ 0.55, pick-and-place ≥ 0.35, stacking2 ≥ 0.20.

### H2 — Never-seen tasks in a few tries (the headline)

This is where MU's mechanism should win and published methods are weakest. On Meta-World's never-seen test tasks,
nothing published clearly exceeds about 40% after 50M–400M steps of meta-training. METTA (2026) claims over 50%; we
have checked only its abstract (OBS 5.292).

- **Meta-World ML45** (Meta-World+, `metaworld` 3.x, v3 tasks [R1, R2]):
  - **The test tasks:** bin-picking, box-close, hand-insert, door-lock, door-unlock. They are never played before the
    test, but they are no longer unseen by us: MU was measured on them on 14 occasions (OBS 5.161–5.251), and
    box-close's traces shaped a rule (OBS 5.240, 5.245; ADR-E79). The final run uses goals never drawn (ADR-E78).
  - **Before the test:** MU plays (reward-free), then lives (success as food), only in the 45 training environments,
    ≤ 1M steps in all.
  - **The protocol is the baselines' own:**
    - goals are hidden (zeroed in the observation), so MU must find them from the reward it feels;
    - 10 adaptation episodes per test task, then 3 evaluation episodes per goal;
    - an episode succeeds if any step succeeds.
    Meta-World+ reports IQM with 95% intervals over 10 seeds [R1], and so do we.
- **Numbers to beat** (meta-test success on ML45, %):

| method | ML45 test | meta-training | source |
|---|---|---|---|
| MAML / RL² / PEARL | 39.9 / 33.3 / 22.0 (each task's best during training) | ≈ 4×10⁸ steps | [R3] v2, Table 1 |
| RL² / MAML / AMAGO-2, re-run with V2 rewards | 36.8 / 32.4 / 11 | 90M steps (repository scripts) | [R1] Tables 8, 10 |
| SDVT-LW | 31.2 | 400M | [R11] |
| hierarchical transformers (HTrMRL) | ≈ 40 | 50M | [R12] |
| MuZero, no adaptation, from pixels | 17.7 | 50M frames | [R14] |

  ML10 runs the same way. Its test tasks are drawer-open, door-close, shelf-place, sweep-into and lever-pull; the best
  published is DICP's 46.9 [R15].
- **Target (pre-registered).** ML45 ≥ 60% after the 10 adaptation episodes: 1.5 times the best published, from about
  1/50 of the smallest meta-training budget above. Stretch: ≥ 80%.
- **Context only, not a fair comparison.** Single-task TD-MPC2, trained on these very five tasks, reaches 74.7% on them
  after 100k steps each (computed from its released runs [R4]).
- **The figure that makes the claim believable.** For every test task: the training task whose felt episode MU mapped
  (door-lock onto lever-pull or handle-press, say), and the success after each try. K4 makes it faithful.
- **Human reference.** In the Virtual Tools game, people solved 81% of new physical puzzles in 4.5 attempts on
  average, and rarely needed more than 5 to 10 [S8]. SSUP needed 4.24 attempts; a DQN pretrained on 4,500 levels
  solved them "at a rate barely over chance". We report:
  - MU's success after each try, beside those curves;
  - AUCCESS, PHYRE's few-attempt metric, log-weighted over attempts 1–100 [S36].
- **CausalWorld's never-seen task:** towers, by composing stacking (T2: above the still hand's 0.20 in ≥ 40% of
  worlds); and recovery within the episode after mid-episode shifts of mass and friction.

### H3 — Meta-World's 50 tasks: success from a sliver of the experience, with a tenth of the parameters

- **Protocol.** Three evaluations of the same MU:
  1. Meta-World+'s standard [R1, R2]: each of the 50 tasks over its 50 goals, 500-step episodes, success if any step
     succeeds.
  2. TD-MPC2's own protocol, so its released per-task runs compare directly: 200 steps with action repeat 2, success
     at the last step, its task versions [R4]. Its environment wrapper is read before running, so steps are counted
     the same way.
  3. SEAR's: the 20 hardest tasks (ranked by SimbaV2's score), Meta-World v3, success at the last step, 10 seeds
     [SEAR].
- **MU's budget.** Every step counts:
  - one shared reward-free play of ≤ 1M steps across the 50 environments (≤ 20k per task);
  - then ≤ 10 trial episodes per task.
  That makes ≤ 25k steps per task in all, plotted on the same log axis as the baselines.
- **Numbers to beat.** Mean success over the 50 tasks, computed from TD-MPC2's released per-task runs (3 seeds)
  [R4]. Its first evaluation after the start is at 100k steps; there is nothing below.

| method (learned parameters) | 100k steps | 200k | 500k | 1M | 2M |
|---|---|---|---|---|---|
| TD-MPC2 (5.39M) | 67.6 | 82.1 | 92.1 | 94.9 | 95.7 |
| TD-MPC (≈ 1M) | 56.5 | 73.3 | 81.5 | 87.3 | 90.5 |
| SAC | 31.1 | 42.0 | 54.3 | 62.9 | 75.5 |
| DreamerV3 (≈ 20M) | 31.0 | 35.1 | 37.5 | 40.7 | 40.7 |

  On SEAR's 20 hardest tasks at 1M steps, IQM success: SEAR 0.84, SimbaV2 0.62, CQN-AS 0.61 ([SEAR] Table 3, 10
  seeds). Other published results:
  - BRC ≈ 0.91 on all 50 at 500k steps, with ≈ 256M parameters [R6];
  - BRO IQM 1.00 on 15 hard tasks at 1M [R5];
  - Newt (ICLR 2026) re-ran single-task TD-MPC2 on the current Farama Meta-World and got 0.79 after 5M steps on 49
    tasks [R10]. Results move with the version, which is one more reason to run several protocols.
- **Parameter-matched, one mind for all tasks.** Multi-task SAC with 517K parameters reaches IQM ≈ 0.55 on MT50
  (McLean et al., RLC 2025, Fig. 1 [R20]). The best published multi-task method, MOORE, reaches 72.9 [R19].
- **Targets (pre-registered).** With ≤ 25k steps per task, one mind and no task IDs:
  - mean success ≥ 67.6%, TD-MPC2's level at 100k: at least 4× its sample efficiency at the first point it reports;
  - IQM ≥ 0.70 on all 50 tasks, above the parameter-matched multi-task SAC's 0.55;
  - IQM ≥ 0.62 on SEAR's 20 hardest tasks (SimbaV2's level at 1M), with 1/40 of its steps.
  Stretch: ≥ 75.5% (SAC's level after 2M steps, with 80× less experience), and SEAR's 0.84.
- **Gate G2** (2026-12-07): ≥ 6 of MT10's 10 tasks at ≥ 50% within the budget. MT10 is reach, push, pick-place,
  door-open, drawer-open, drawer-close, button-press-topdown, peg-insert-side, window-open and window-close [R2].
- **The hardest tasks, reported separately.** TD-MPC2's own weakest at 2M steps are disassemble (66.7%), push-back
  (66.7%) and pick-place-wall (73.3%). Others named hard are shelf-place, stick-pull, stick-push, assembly and
  hand-insert [R22, R6]. MU's composition (the tool, then the target) is tested exactly there.

### H4 — OGBench: composing many objects from play

OGBench (Park, Frans, Eysenbach & Levine, ICLR 2025 [OGBench]) matches MU's story exactly: a UR5e arm learns from a
dataset of reward-free play, then must reach goal configurations of 1–4 cubes. Offline goal-conditioned RL fails as
the cubes multiply.

- **Protocol** (the benchmark's own):
  - state observations and the `play` datasets (1M transitions; 3M for cube-triple; 5M for cube-quadruple);
  - 5 fixed evaluation goals per environment, 50 rollouts per goal, binary success;
  - 8 seeds.
  - MU learns only from the dataset, with no interaction before evaluation, as the baselines do. Its world model, hand
    model and felt episodes all come from the play data. Its felt memory is reset before each evaluation rollout.
- **Numbers to beat** (success %, play datasets, state, [OGBench] Table 2):

| environment | GCBC | GCIVL | GCIQL | QRL | CRL | HIQL |
|---|---|---|---|---|---|---|
| cube-single | 6 | 53 | **68** | 5 | 19 | 15 |
| cube-double | 1 | 36 | **40** | 1 | 10 | 6 |
| cube-triple | 1 | 1 | 3 | 0 | **4** | 3 |
| cube-quadruple | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | 5 | 42 | **51** | 5 | 19 | 38 |

- **Targets (pre-registered).** cube-single ≥ 90, cube-double ≥ 60, cube-triple ≥ 30, cube-quadruple ≥ 10, scene ≥ 51.
  The triple and quadruple cubes are where composition from core knowledge (supporters first, clear a goal that is
  occupied) should beat value learning by an order of magnitude.
- **Gate G4** (2026-12-21): cube-double ≥ 40 (GCIQL's level).
- **Out of date (OBS 5.293, 2026-11-23).** The table above lists OGBench's original baselines. With the same play
  data, newer methods score:
  - cube-double: DSHARSA 80;
  - cube-triple: QC 23 [19, 27], QSO 22;
  - cube-quadruple: QSO 4 [4, 5];
  - compositional planners: C-MCTD 75 ± 12 and 82 ± 11, RCD 60 and 55 (2000-step episodes), MCTD-Replan 40 and 24.

  The 2025–26 papers use oraclerep goals, on which the same methods score higher (cube-double: GCIQL 40 with full
  goals, IQL 64 with oraclerep). If ADR-E88 is accepted, its gates and tier rule replace the targets and G4 above:
  tier A needs triple ≥ 85 and quadruple ≥ max(re-run C-MCTD, 82) + 8.

### H5 — Understanding: what MU's models know, against models of the same size and data

Every test compares MU's object-centric world model with two controls trained on the same play, with the same
parameter budget: a flat MLP ensemble on the state vector (PETS-style), and the same model untrained.

| test | what it shows | protocol | threshold (pre-registered, math/18 §3.1) |
|---|---|---|---|
| U5 prediction across tasks | structure carries to tasks never seen | each task held out of the model's training; motion explained on it vs on seen tasks | unseen ≥ 0.9 × seen (done on CausalWorld: 78 vs 78%, 85 vs 86%, 84 vs 86%) |
| U7 violation of expectation | infant-like expectations of solids, support, continuity, contact causality, inertia | 2 × 2 designs from real trajectories, impossible vs matched possible events, scored with IntPhys's metrics: pairwise accuracy (the impossible event more surprising) and absolute error 1 − AUC [S15, S18] | pairwise accuracy ≥ 0.8 per concept; untrained ≈ 0.5; the flat model below MU |
| U6 counterfactuals | Pearl's third rung | save the simulator state, take an action MU did not, compare with what MU imagined | counterfactual error ≤ 1.5 × factual error |
| U8 hidden causes, felt | MU feels what vision cannot see | its felt load and needed squeeze after one lift, against the true mass (CausalWorld's `state`), over P1/P2 worlds | Pearson r ≥ 0.6 |

**Context for U7, in the paper's words.** Those benchmarks are video-based and ours is state-based, so we take their
metric, not their numbers. Video models are mixed:
- V-JEPA reaches 98% pairwise accuracy on IntPhys [S16];
- on IntPhys 2, humans score 96% and the best models about 57% [S17];
- in PLATO, object-centric models pass all five concepts while a flat model passes only 2 of 5 [S18].
The comparison that counts is ours too: object-centric against flat, at equal data and size.

**Human-like signature 1: a weight anticipated after one lift.**
- People set their grip and lift forces for the next lift from the previous lift's weight [S9]. With a novel,
  unusually heavy object they adapt "within the first few trials" [S10]. Children reach adult-like use of the last
  lift at 8–11 years [S11].
- MU lifts a block of unseen mass twice. On lift 2, the lead at lift-off should already carry lift 1's felt load.
  Measure: the fraction of the needed lead present at lift-off, lift 1 vs lift 2.

**Human-like signature 2: transfer from two compared cases.**
- People given one analog story solve the convergence problem 21% of the time before a hint; given two, 45% (Gick &
  Holyoak 1983 [S31]).
- MU's T5 (math/18): a schema induced from two compared felt successes, against the better single source episode, on
  a new kind of object.

### H6 — It knows itself, and its emotion pays

- **K1 metacognition.** Before every attempt, MU states p(success) from its imagined outcome and its memory's gut.
  - Report calibration (expected calibration error, Brier) and metacognitive sensitivity: meta-d′/d′, the M-ratio
    (Maniscalco & Lau 2012; Fleming & Lau 2014 [S21, S22]), with AUROC2 beside it.
  - Many such measures depend on task performance [S23], so they are compared at matched d′.
  - Threshold: M-ratio ≥ 0.6, above a confidence read from the world model alone.
  - Novelty: meta-d′ has been computed for trained deep networks (Webb et al. 2023 [S27]), but we found no
    peer-reviewed report of it for a reinforcement-learning agent's confidence in its own actions.
- **K2 knowing what it does not know.** Confidence falls on never-seen objects and tasks (AUROC, seen vs unseen,
  ≥ 0.8), and exactly there MU thinks deeper, acts more boldly, or asks.
- **K3 self vs world.** CausalWorld can change MU's own finger masses, or the block's mass. MU must blame the right
  one (hand-model surprise vs world-model surprise) ≥ 90% of the time.
- **K4 faithful explanations.** MU names the analog behind each choice. Removing that analog from memory changes the
  choice ≥ 80% of the time.
- **E1-MU3: emotion buys performance** (pre-registered in ADR-E57). Pooled over all 47 CausalWorld protocols × 20
  worlds, paired by world:
  - emotion − fixed > 0, with its 95% interval above 0, and no task worse by more than 0.02;
  - E1b: emotion − z_mean > 0 (the feeling's content matters, not just having knobs).
- **E5: where it matters.** Emotion's gain is larger in volatile worlds (mid-episode shifts) than in still ones: an
  interaction test.
- **E3: appraisal signatures.** Event-locked changes of the feeling after a slip (surprise), a stall (frustration), a
  recovery (relief): Cohen's d ≥ 0.8.
- **What it chooses, and where.** A figure of the acts emotion picks by phase and situation: deeper thought before a
  never-seen task, caution on a swinging block, persistence on a heavy lift, letting go after repeated stalls.

### H7 (stretch) — physics puzzles with human data: the Virtual Tools game and PHYRE

Dawit approved these as stretch goals (2026-10-20). They are decided at gate G3 (Dec 14), after checking that they
install and run.
- **The Virtual Tools game** (Allen, Smith & Tenenbaum 2020 [S8]).
  - 20 levels of 2D physics puzzles: place a tool so a ball reaches a goal.
  - Humans solved 81% in 4.5 attempts on average; SSUP needed 4.24.
  - MU plays on the same levels, and its attempts-to-solution are plotted against the human data, level by level (as
    SSUP was).
- **PHYRE** (Bakhtin et al., NeurIPS 2019 [S36]).
  - Its cross-template setting tests transfer to never-seen kinds of puzzle, a direct test of isomorphic thinking.
  - The best cross-template AUCCESS on PHYRE-B was 56.2, against 77.6 within templates.
  - Target: at least the best published cross-template AUCCESS.

Both need a 2D adapter and a world model learned in their own physics. The thinking (thought experiments, stories,
mapping, the gut) is unchanged. For NeurIPS, Crafter (a body that gets hungry, thirsty and tired) tests emotion and the
gut in a game.

### H8 — Learning from a parent (math/19 §2.8, F8–F11)

The parent teaches only on training tasks, never on the test tasks:
- one demonstration doubles the child's next-try success (F8);
- one alarm from the parent is enough to avoid a dangerous grip (F10);
- a second generation learns in half the life (F11);
- stretch: a TriFinger parent teaches a Sawyer child (F9).

Results that use demonstrations are compared with one-shot and cross-embodiment imitation methods.

---

## 3. The mechanism: ablations at equal compute

Each lesion keeps the imagination budget the same, and must lose only its own ability (the double dissociation,
math/18 T7):

| lesion | what is removed | predicted to lose | predicted to keep |
|---|---|---|---|
| memory off | no felt episodes; candidates from the grasp reflex | one-shot transfer (T1), first-try success, H2 | world-model prediction (U5) |
| analogy off | episodes copied by surface (same fingers, same faces), no structure mapping | transfer to new arrangements, tasks and robots (H2) | in-distribution skill |
| imagination off | the first analog acted, unimagined | where the first analog fails (T3) | easy worlds |
| composition off | no core-knowledge subgoals; the nearest goal first | three and four cubes (H4), stacking, towers | single objects |
| emotion off | the habit's acts; or z held at its mean | E1-MU3 gains, E5 | everything else |
| object-centric off | the flat world model | U5, U7, unseen tasks | seen tasks, partly |
| learned hand off | the commanded fingertips taken as reached | contact precision, holding | reaching |
| felt weight off (hold_i 0) | no load model | heavy blocks (P1/P2), U8 | light blocks |
| touch off | no contact sensing; contact read from the world model | slips and drops caught late | free motion |

Each lesion's effect is reported with paired bootstrap intervals over the same worlds.

---

## 4. Fairness rules (written into the paper)

1. **The same observations as the baselines.**
   - CausalWorld: its structured state.
   - Meta-World: its 39-number state (hand position, gripper opening, the position and orientation of two objects,
     the same for the previous step, and the goal, zeroed in ML45 [R1]). Plus the robot's own proprioception and touch
     (its pads' positions, contact forces), which a robot with force sensors in its fingers has. MuJoCo also labels
     each contact with the object touched, and MU uses the label; no real touch sensor gives it. The touch-off lesion
     shows what touch buys.
   - OGBench: its state observations and its datasets, nothing more.
   - Meta-World, MU only: a depth view of the table from above, taken before acting in each new scene (rays cast
     straight down in MuJoCo every 2 cm, and every 5 mm over each thing in the configuration behind 0.847; the arm
     left out). It holds heights only, as an ideal depth camera gives them (no noise, no gaps). The baselines do not
     get it.
   - No camera images, in MU or in the baselines: stated as a limitation, with perception as future work.
2. **Every environment step is counted:** play, life and trials. Baselines are read at matched budgets from their own
   published curves.
3. **One configuration.** There is no per-task tuning. Per-robot tuning is not yet gone: the CausalWorld and
   Meta-World minds are separate, each with its own switches set on its own benchmark (ADR-E83; OBS 5.292). The only
   per-task quantity is food, set by one rule (break-even at the habit; ADR-E57). The felt judge (ADR-E87) breaks this
   rule: it is a table per task, keyed by the task's name, so it stays out of the headline (OBS 5.287, 5.288).
4. **Lockbox.** World seeds for the final test runs are drawn now from a seed no run has used, and touched once.
   For Meta-World, the ML45 test tasks are never played before the test.
5. **Published numbers are cited, never re-tuned.** Where we must run a baseline (the flat-model controls of H5), it
   gets the same data, budget and parameter count.
6. **Double-blind.** The submitted code and every document in it are anonymized: no names, including "MU is Dawit
   Chun's idea", which returns in the camera-ready. Code goes in as an anonymous repository frozen at the deadline
   [S4].

---

## 5. Statistics and reporting

- **Seeds.** 5 independent seeds on CausalWorld (expensive), 10 on Meta-World (as Meta-World+), 8 on OGBench (as
  OGBench). Use 10 wherever a difference is contested.
- **Aggregates.** IQM with stratified bootstrap 95% intervals, performance profiles, and probability of improvement
  (rliable: Agarwal et al., NeurIPS 2021).
- **Lesions and arms.** Paired bootstrap over identical worlds.
- **Pre-registration.** The predictions in math/18 §3–§5 (2026-10-17), ADR-E57 (2026-10-19) and this plan
  (2026-10-20) are dated by commit. The appendix lists every one with its outcome, including the failures.
- **Compute.** Every number comes with its config, commit, hardware and GPU-hours.

---

## 6. What must be built, in order (unit checks on the Mac, runs on the box)

**CausalWorld (weeks 1–3):**
1. The prepared queue (`run_queue_cw5_mind3.sh`, 2.5 h of box): the felt-weight and twist fixes A/B, MU-3's life,
   then emotion vs habit on every protocol.
2. Diagnose what still fails in picking, pick-and-place and stacking2, from traces of 5 failed worlds each. Fix only
   with general physical rules, never per task. Candidates already seen:
   - placing precisely: lower within 6 mm, correct xy while lowering, treat placed blocks as obstacles;
   - the block's yaw against the goal's;
   - carrying over the middle of a wall.
3. Log what H5–H6 need:
   - p(success) before each attempt (K1);
   - the felt load, and the true mass from `state` (U8);
   - the analog used (K4);
   - z with events (E3).
4. Counterfactuals: a `save` / `restore` command in `cw_server` (pybullet saveState).
5. Violation of expectation: an event generator for the five concepts, built from real play trajectories.

**Meta-World (weeks 4–8), the critical path:**
1. **Adapter** `mw_objects.py`: the objects and the gripper's two pads, from Meta-World's state and the robot's
   proprioception; touch from MuJoCo contacts. Pin `metaworld` 3.1.1 and its MuJoCo 3.3.0, because later MuJoCo
   versions changed contacts [R2]. Object extents are learned from touch during play (where the pads stop, in the
   object's frame): what a thing is, felt by the body. The simulator's geometry is a disclosed, ablated fallback.
2. **The Sawyer's hand model**, learned from play: the same `HandWorld`, with two pads plus the hand.
3. **Play:** reward-free babbling with the grasp reflex, about 1M steps in all: in all 50 environments for H3, and in
   only the 45 training environments for ML45.
4. **Felt episodes of contact that moved something:** where the hand touched, how it moved, and how the object moved
   (pushed, pulled, turned, lifted). CausalWorld's pinch-lift is one kind of these.
5. **The general contact grammar:** approach → contact (touch or grip) → move with the object → release. The same
   sentence presses a button, opens a drawer or a door, and picks and places. Effector targets go through the robot's
   body schema (the learned hand model inverts them).
6. **A goal that is not given (ML45).** When the goal is hidden, MU treats it as a hidden cause:
   - it feels where reward rose during its tries;
   - the analog suggests which object to move and in which direction;
   - each try refines the felt goal, and the felt goal becomes the subgoal.
   This is U8's machinery, applied to goals.
7. **The body on the Sawyer:** effort from commands, wear from contact forces, the same emotion. The life runs on the
   training tasks.
8. **Tests:** MT10 first (gate G2), then all 50, then ML10 and ML45.

**OGBench (weeks 8–9).** It reuses Meta-World's gripper adapter for the UR5e:
- the world model, hand model and felt episodes come from the `play` dataset;
- the composition machinery from CausalWorld (supporters first, clear an occupied goal);
- cube-single and cube-double first (gate G4), then triple, quadruple and scene.

**Optional upgrade, if time allows: learned, not designed.** Today the pinch height is clipped to the upper middle of
the face, because we, the designers, saw the pendulum. Let MU learn it instead:
- no clip;
- a gut feeling for grips whose block swung (somatic markers, across lives).
That turns a human insight into a felt one, and makes a striking figure (E4).

---

## 7. Compute and cost (box at about $1–1.5 an hour)

| stage | box hours |
|---|---|
| CausalWorld: the prepared emotion queue | 2.5 |
| CausalWorld: diagnosis and fix A/Bs (about 4 rounds) | 4 |
| CausalWorld: final, 5 seeds × (play, models, life, 50-world tests) | 20 |
| CausalWorld: understanding battery and lesions | 8 |
| Meta-World: play, models, development runs | 12 |
| Meta-World: final, 10 seeds × (play, models, life, 50 tasks, ML10, ML45) | 20 |
| Meta-World: lesions | 6 |
| OGBench: models from the datasets, 8 seeds of evaluation | 6 |
| **total** | **≈ 78 h, about $80–120** |

Meta-World and OGBench run on MuJoCo and are fast; CausalWorld is the expensive part. Every queue pulls its results
as each stage lands, and is first checked on the fake simulator, which costs nothing.

---

## 8. Timeline and gates

ICML 2027's dates are not yet announced; only its region (South America) is [S1]. ICML 2026's dates are the guide:
abstract 23 January, paper 28 January, both AoE [S2]. We plan for **abstract 2027-01-21 and paper 2027-01-26**, and
re-check the official site monthly.

| weeks | dates | what | gate |
|---|---|---|---|
| 1 | Oct 20–26 | the prepared emotion queue; K1/U8/K4 logging; adapter design; read TD-MPC2's and SEAR's Meta-World wrappers | E1-MU3 read |
| 2–3 | Oct 27–Nov 9 | CausalWorld fixes for picking, pick-and-place, stacking2; counterfactual and VoE tools | **G1** Nov 9: picking ≥ 0.55, pick-and-place ≥ 0.35, stacking2 ≥ 0.20 |
| 4–5 | Nov 10–23 | Meta-World adapter, Sawyer hand model, play, felt contact episodes | the hand model explains ≥ 90% of motion; play touches every task's objects |
| 6–7 | Nov 24–Dec 7 | the general contact grammar; MT10 | **G2** Dec 7: ≥ 6 of 10 at ≥ 50% |
| 8 | Dec 8–14 | all 50 tasks; ML10, ML45 (goals from reward) | **G3** Dec 14: ML45 ≥ 40% (the best published); the 50 tasks ≥ SAC's 62.9% at 1M |
| 9 | Dec 15–21 | OGBench cubes | **G4** Dec 21: cube-double ≥ 40 |
| 10–11 | Dec 22–Jan 4 | final runs (all seeds, lockbox); understanding battery; lesions | every H has its number |
| 12–14 | Jan 5–26 | writing, figures, appendix, anonymized code; abstract Jan 21 | submit Jan 26 |

---

## 9. The paper

**Format** (ICML 2026's rules [S3, S4]):
- 8 pages of main text;
- references, a required impact statement and unlimited appendices in the same PDF;
- one more page in the camera-ready;
- code encouraged; reproducibility is weighed in the decision.

**Title candidates:**
- *Thinking with the Body: Robot Manipulation from a Handful of Felt Experiences, with Half a Million Parameters*
- *MU: Analogy, Felt Memory and Emotion for Robot Manipulation Without Scale*

**Sections:**
1. **Introduction (1 page).**
   - The gap: RL needs millions of steps per task and does not transfer; big models need internet-scale data; people
     need a handful of tries.
   - The thesis: structure, not scale.
   - Contributions C1–C5.
2. **MU (2 pages).**
   - Figure 1, the loop: analogy proposes, imagination tests, emotion steers, memory keeps.
   - The world and hand models; felt memory and structure mapping; the contact-event grammar.
   - Emotion as learned allostasis choosing mental acts, with safe improvement.
   - The life.
3. **Experiments (3.75 pages).**
   - 3.1 Never-seen tasks (H2): Figure 2, success after each try on ML45 and ML10, beside meta-RL and the human curve,
     with the analog each task was mapped from.
   - 3.2 Learning from little (H3, H4): Figure 3, IQM success against environment steps (log x) on Meta-World's 50
     tasks and SEAR's 20 hardest, with parameters in the legend. The OGBench table.
   - 3.3 Transfer across physics (H1): Table 1, against the nine CausalWorld agents.
   - 3.4 Understanding (H5): Figure 4. Violation of expectation by concept; counterfactual error; felt mass against
     true mass; the two-lift anticipation.
   - 3.5 Self-knowledge and emotion (H6): Figure 5. Calibration and meta-d′; emotion's acts by situation; E1 and E5.
   - 3.6 Ablations: Table 2, the double dissociation.
4. **Related work (0.75 page):**
   - model-based RL (Dreamer, TD-MPC2, WIMLE) and scaled model-free RL (BRO, BRC, SimbaV2, MR.Q, SEAR); meta-RL;
   - episodic control (MFEC, NEC);
   - intuitive physics and object-centric models (Battaglia; PLATO; V-JEPA's intuitive physics);
   - sample-simulate-update (SSUP) and few-attempt physical reasoning (PHYRE, Phy-Q);
   - analogy (Gentner; Hofstadter; Gick & Holyoak), and Robo-ABC as the closest robot work;
   - emotion and homeostasis in RL; core knowledge.
5. **Limitations (0.5 page):** state, not camera images (on Meta-World MU also has an ideal depth view, and touch
   labelled by object, both read from MuJoCo); the innate structure, stated; simulators only.
6. **Appendix:** every pre-registered prediction with its outcome; per-task tables; compute; the full configuration.

---

## 10. What reviewers will ask, and the answers we must have

| question | answer (and the evidence that must exist) |
|---|---|
| "This is a hand-engineered controller with learned models." | What is innate is listed (§1), and it is generic: one configuration for all of a robot's tasks (one across robots is not yet met). Many quantitative choices are felt or learned, but some are designed: the pinch-height clip, the reflexes' steps and caps, the placing tolerance and the gain of Meta-World's verbs. Removing the designed rules is pre-registered (OBS 5.291) and not yet run. The "learned, not designed" pinch (§6) would show MU discovering what we had designed. |
| "Privileged state." | The same state the baselines get, and no camera images on either side. On Meta-World MU also takes a depth view from above (rays cast in MuJoCo: heights only, as an ideal depth camera gives them); the baselines do not. Proprioception and contact forces are a robot's own; which object a contact is with is MuJoCo's label, which no real sensor gives. The touch-off lesion shows what touch buys. |
| "Unfair step counting." | All of MU's steps are counted, play included, on the same axis as the baselines' published curves. On OGBench, MU uses the same dataset and nothing else. |
| "Emotion is hyperparameter scheduling." | Functionally yes: that is the claim, emotion as learned meta-control. What is new: it is learned from forecasting the body, departs only on sure evidence, and has lesion evidence. z_mean loses (E1b), the gain is where it was predicted (E5), and its appraisals look like emotions (E3). |
| "Human-like is anthropomorphism." | Every word is operational: a test from the human literature, a control, and a threshold fixed before the data. |
| "Cherry-picked." | All tasks, all protocols, pre-registered tests, a lockbox, failures reported. |
| "Why no locomotion (DMC, HumanoidBench, MyoSuite)?" | This paper is about manipulation. MU's core without grasping is the NeurIPS follow-up, and WIMLE, SimbaV2 and XQC define those comparisons. |
| "Does it scale to vision and real robots?" | The limitations section. The felt-touch adapter is the bridge; real-robot work comes next. |

---

## 11. Risks and fallbacks

1. **Meta-World slips past G2.** The paper keeps CausalWorld (TriFinger) and OGBench (UR5e): two robots, transfer
   across physics, composition where offline RL scores near zero, the full battery, emotion, lesions. That is tier B,
   still ICML. Meta-World goes to NeurIPS (~May).
2. **E1-MU3 fails** (emotion ≤ habit). Report it, as pre-registered. Emotion's role is then shown where it was
   predicted to matter (E5, E3), not as a headline gain.
3. **CausalWorld picking and placing stay weak** (G1 missed). H1 is reported on pushing and picking, with
   pick-and-place and stacking2 as limitations, and the weight moves to Meta-World and OGBench.
4. **Credits.** The order above puts the cheapest decisive runs first. Every queue is checked on the fake simulator
   before it costs anything.
5. **Version drift.** Meta-World numbers move with versions and protocols ([R10]: TD-MPC2 0.79 vs 0.96). Every
   comparison names its protocol, and the main ones are run in the baseline's own protocol.

---

## 12. Sources checked on 2026-10-20

**Conference and benchmark rules:**
- [S1] ICML, Future Meetings: 2027 in South America (icml.cc/Conferences/FutureMeetings).
- [S2] ICML 2026 Dates: abstract Jan 23, paper Jan 28 2026 AoE; notification Apr 30 (icml.cc/Conferences/2026/Dates).
- [S3] ICML 2026 Call for Papers: 8 pages, impact statement, author LLM use allowed with authors responsible, dual
  submission rules (icml.cc/Conferences/2026/CallForPapers).
- [S4] ICML 2026 Author Instructions: code as an anonymous zip or frozen anonymous repository; reproducibility
  weighed (icml.cc/Conferences/2026/AuthorInstructions).
- [S5] ICML 2026 LLM policy for reviewing: authors choose Policy A (no LLMs) or B (icml.cc/Conferences/2026/LLM-Policy).

**CausalWorld:**
- [S6] Ahmed, Träuble et al., CausalWorld, ICLR 2021 (arXiv:2010.04296 v2): PPO 100M, SAC and TD3 10M timesteps,
  dense rewards, 5 seeds, curricula 0–2, 200 evaluation episodes per protocol.
- [S7] The CausalWorld repository, `scripts/reproduce_experiments.py`: structured observations, joint-position
  actions, skip_frame 3 (github.com/rr-learning/CausalWorld).

**Human and cognitive references:**
- [S8] Allen, Smith & Tenenbaum, PNAS 117:29302 (2020): humans solved 81% in 4.5 attempts; SSUP 4.24 attempts.
- [S9] Johansson & Westling, Exp Brain Res 71:59 (1988): forces programmed from the previous lift's weight.
- [S10] Gordon, Westling, Cole & Johansson, J Neurophysiol 69:1789 (1993): a novel dense object adapted to within the
  first few trials.
- [S11] Forssberg et al., Exp Brain Res (1992): use of the last lift matures at 8–11 years.
- [S12] Baillargeon & DeVos, Child Development 62:1227 (1991).
- [S13] Spelke et al., Psychological Review 99:605 (1992).
- [S14] Baillargeon, Spelke & Wasserman, Cognition 20:191 (1985).
- [S15] Riochet et al., IntPhys 2019, IEEE TPAMI 44:5016 (2022): relative error; absolute error = 1 − AUC.
- [S16] Garrido et al., arXiv:2502.11831 (2025): V-JEPA, 98% pairwise accuracy on IntPhys.
- [S17] Bordes et al., IntPhys 2, arXiv:2506.09849 (2025): humans 96.4%, V-JEPA 2 57.5%.
- [S18] Piloto et al., Nature Human Behaviour 6:1257 (2022), PLATO: object-centric models 0.66–0.89 across five
  concepts; a flat model above chance on 2 of 5.
- [S19] Bear et al., Physion, NeurIPS D&B 2021.
- [S20] Tung et al., Physion++, NeurIPS 2023.
- [S21] Maniscalco & Lau, Consciousness and Cognition 21:422 (2012).
- [S22] Fleming & Lau, Front Hum Neurosci 8:443 (2014).
- [S23] Rahnev, Nature Communications 16:701 (2025): many metacognition measures depend on performance.
- [S24] Naeini et al., AAAI 2015 (ECE).
- [S25] Guo et al., ICML 2017 (calibration).
- [S26] Hendrycks & Gimpel, ICLR 2017 (AUROC of confidence).
- [S27] Webb et al., Nature Communications (2023): meta-d′ for deep networks.
- [S30] Gick & Holyoak, Cognitive Psychology 12:306 (1980).
- [S31] Gick & Holyoak, Cognitive Psychology 15:1 (1983): two analogs 45% vs one 21% before a hint.
- [S32] Gentner, Cognitive Science 7:155 (1983).
- [S36] Bakhtin et al., PHYRE, NeurIPS 2019: AUCCESS.
- [S37] Xue et al., Phy-Q, Nature Machine Intelligence 5:83 (2023).
- [S40] Ju et al., Robo-ABC, ECCV 2024 (arXiv:2401.07487): analogy by memory retrieval and contact mapping.

**Meta-World and its baselines:**
- [R1] McLean, Chatzaroulas et al., Meta-World+: An Improved, Standardized, RL Benchmark, NeurIPS 2025 D&B
  (arXiv:2505.11289): reward versions, protocols, evaluator, IQM over 10 seeds, re-runs of meta-RL.
- [R2] The Farama Foundation's Metaworld repository and release notes: 3.1.1 (Jun 2026) pins MuJoCo 3.3.0; the MT10
  and ML test-task lists in `env_dict.py`.
- [R3] Yu, Quillen, He et al., Meta-World, CoRL 2019 (PMLR v100), and arXiv:1910.10897 v2 (Table 1).
- [R4] Hansen, Su & Wang, TD-MPC2, ICLR 2024 (arXiv:2310.16828), with per-task CSVs (github.com/nicklashansen/tdmpc2):
  5,389,930 parameters; the means at matched budgets above are our own computation from them.
- [R5] Nauman et al., BRO, NeurIPS 2024 (arXiv:2405.16158).
- [R6] Nauman, Cygan, Sferrazza, Kumar & Abbeel, BRC, NeurIPS 2025 (arXiv:2505.23150).
- [R10] Hansen, Su & Wang, Newt, ICLR 2026 (arXiv:2511.19584).
- [R11] Lee, Cho & Sung, SDVT, NeurIPS 2023.
- [R12] Shala, Biedenkapp & Grabocka, HTrMRL, arXiv:2402.06402 (2024).
- [R13] Grigsby et al., AMAGO-2, NeurIPS 2024 (arXiv:2411.11188).
- [R14] Anand et al., ICLR 2022 (arXiv:2111.01587): MuZero on ML45.
- [R15] Son, Lee & Kim, DICP, ICLR 2025 (arXiv:2502.19009).
- [R19] Hendawy, Peters & D'Eramo, MOORE, ICLR 2024 (arXiv:2311.11385).
- [R20] McLean et al., Multi-Task RL Enables Parameter Scaling, RLC 2025 (arXiv:2503.05126).
- [R22] Seo et al., Masked World Models, CoRL 2022 (arXiv:2206.14244): the hard Meta-World tasks.

**2025–2026 algorithms and other benchmarks:**
- [SEAR] Nagy, Celik, Gospodinov, Seligmann, Liao, Kaushik & Neumann, SEAR: Sample Efficient Action Chunking
  Reinforcement Learning, NeurIPS 2026 (arXiv:2603.01891): Meta-World v3's 20 hardest tasks, success at the last
  step, 1M steps, 10 seeds, IQM 0.84 (SimbaV2 0.62).
- [WIMLE] Aghabozorgi, Moazeni, Zhang & Li, WIMLE, ICLR 2026 (arXiv:2602.14351): DMC, MyoSuite, HumanoidBench; no
  manipulation benchmark.
- [SimbaV2] Lee et al., Hyperspherical Normalization for Scalable Deep RL, ICML 2025 (arXiv:2502.15280): ≈ 5M
  parameters; no Meta-World.
- [MR.Q] Fujimoto et al., Towards General-Purpose Model-Free RL, ICLR 2025 (arXiv:2501.16142): 4.1M parameters; no
  Meta-World.
- [XQC] Palenicek et al., ICLR 2026 (arXiv:2509.25174).
- [FlashSAC] Kim et al., arXiv:2604.04539 (2026).
- [DreamerV3] Hafner et al., Nature 640 (2025).
- [OGBench] Park, Frans, Eysenbach & Levine, OGBench: Benchmarking Offline Goal-Conditioned RL, ICLR 2025
  (arXiv:2410.20092): environments, datasets, protocol, Table 2.
- [ManiSkill3] Tao et al., RSS 2025 (arXiv:2410.00425): no numeric success table; PPO baselines at 50M steps. Not
  used.
- [MIKASA] Cherepanov et al., ICLR 2026 (arXiv:2502.10550): memory tasks need vision to be hard (PPO from state
  reaches 100%). Not used now.
