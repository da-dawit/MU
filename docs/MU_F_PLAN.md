# MU-F, "felt funnels": the plan to rebuild MU (2026-11-23; proposed in ADR-E88, awaiting Dawit)

**Status.** Nothing in this plan has been run. It came from a design panel (three independent designs, a merge, a red
team on novelty, rules and feasibility, then a revision; OBS 5.293). Every forecast in it is a prior from the Monte
Carlo scripts in `Step 1/scripts/mu_f_plan/`, to be refit on Dec 6 after gates R0 and G1. It does not yet supersede
`docs/ICML2027_PLAN.md`; it will once Dawit accepts ADR-E88.

## 1. The new MU in one paragraph

**MU-F ("felt funnels") learns one small forecast of its own felt future from reward-free play, and every choice it makes reads that forecast.** For each contact event it could start, the forecast gives three chances (success, a failure it can retry, undoing finished work) and how long each outcome takes. MU-F plans by composing these forecasts against the deadline. It acts by re-ranking its policy's samples with a chunk-level reading of the same forecast, and it re-plans after every event. Its abort, risk and smoothing settings are derived from the forecast, not tuned, and one configuration serves every task.

The three parts are functional readings of this loop. The paper presents them as interpretations (after Broekens 2018 and Moerland et al. 2018), not as its novelty.
- **Emotion.**
  - Valence is the TD error of time-to-go.
  - Frustration is sequential evidence that an attempt is failing. It ends the attempt once continuing is forecast to be worse than re-planning.
  - Fear is the forecast risk to finished work.
  - The gut is re-ranking smoothed over the basin.
  - Markers are one-shot updates within the episode.
- **Isomorphic thinking.** One approximately symmetric funnel serves every cube, stack level and object count. Two jump operators re-describe a stuck problem: park the blocker, and treat commuting toggles as a set.
- **The parent** answers the child's calls from the child's own state. This is tested at NeurIPS, because offline OGBench has no parent at test time.

**What is new and defensible:**
1. An event model over three outcomes and their durations. It is learned from unsegmented play including its failures, and it drives composition, recovery and abort.
2. Settings derived from that model that match per-environment tuned optima under one configuration.
3. Flip accounting, which splits each lesion into the choices it changes.

Each piece has prior work (options, STAP, outcome classifiers, CUSUM alarms, TD-error theories of emotion), and the paper cites it.

**The fix to the idea:** at ICML, claim only what one forecast can show on OGBench: composition, recovery, self-calibration, and a small but necessary fast-emotion effect. Four things need choices that OGBench does not offer, so they move to NeurIPS: structure mapping, schemas, the parent and the price of thought.

## 2. Why the present MU is capped

- **The policy is designed, so the parts have nothing to flip.**
  - The decisions come from `subgoals()`, a six-phase machine and 89 switches.
  - By the performance-difference lemma, ΔJ = Σ_t E[1{flip_t}·A_t]. With designed skills, the gut buys −0.026 and +0.003 and the parent −0.053. With learned skills they buy +0.163 and +0.081 (R4).
- **There is no recovery.** Finish = q + (1−q)·p_r, with q = 0.25 and p_r = 0.03 in pick-and-place, and 44% of worlds need a retry. Perfect choice among the present candidates caps P0–P4 at ≤0.63 (R5).
- **Chaos defeats choice.** An 8.7 µm change of squeeze re-rolls the outcome (G ≥ 1.1×10³, about 65× too chaotic to rank). So imagination ranks grips at chance (R5).
- **Retries are worth less than independence suggests (new).**
  - Let a world's success per attempt be π ~ Beta, with mean p and within-world correlation (ICC) ρ. Then a retry after f failures succeeds with α/(α+β+f).
  - At p = 0.85 with up to 3 attempts per event, a 5-event goal succeeds 0.98 at ρ = 0, 0.95 at ρ = 0.1 and 0.81 at CausalWorld's ρ = 0.36. The retry itself falls from 0.85 to 0.54.
  - Recovery is governed by ρ, so it is measured first (R0, §6).
- **The headline numbers do not survive review.**
  - Pick-and-place 0.430 and 0.451 used a judge keyed by task name. The run without the judge (PV2) scores 0.355 [0.333, 0.377]: below the 12-protocol best-of-9's 0.400, and at best level with SAC's 0.376.
  - ML45's 0.749 needs identical resets (0.492 without them; the declared 0.847 scores 0.587 without them), and its test set was measured on 14 occasions.
- **It is not where the field competes.**
  - On OGBench with standard data, value-based RL still scores ≤23 on cube-triple and ≤4 on cube-quadruple ([QSO, Oct 2026, Table 2](https://arxiv.org/abs/2610.12135)).
  - Compositional planners reach 75 ± 12 and 82 ± 11 ([C-MCTD, NeurIPS 2025, Table 3](https://arxiv.org/abs/2510.21361)). The bar is C-MCTD.

## 3. The architecture

**The loop.** MU-F decides at each event boundary or interruption. The gut also acts at every 5-step chunk.
1. **Perceive.**
   - A whitelist wrapper passes only the observation vector, the oraclerep goal and the time to go.
   - Tokens come from the observation's declared per-object slots.
   - Cube size is inferred from stack offsets in play. Each button's position comes from where the effector is when its state flips.
2. **Forecast.** For each event e = (object i → target g), MU-F samples θ (grasp family, offsets) from the parametric policy, never by retrieving data. It reads F_e(y, τ | s, θ) and the end-state model.
3. **Think.** Means–ends regression over unmet goal relations, with plans scored by the pessimistic composed P̂ (§4.0).
   - Parking is always available.
   - In the puzzle, an imagined commute test switches the search to sets.
4. **Act.** The flow policy proposes K = 16 chunks. The chunk critic Q_c(✓ | s, a_{t:t+5}, g), smoothed over execution noise within the data's support, picks one.
5. **Feel.** Track valence δ_t, evidence S_t and surprise z_t. Interrupt when continuing is forecast to be worse than re-planning.
6. **Write and re-plan.** Markers live only within the episode. Every evaluation episode starts from the frozen memory snapshot, and its hash is logged.

| component | innate or learned | params |
|---|---|---|
| tokens: frames of the object and its support, k nearest neighbours, absolute workspace position | innate, declared: object slots, persistence, solidity, support; "at" = within half an object's size | 0 |
| events: one object's contact interval (held object found by co-motion), ending at release; intended target = release point; outcome ✓, ✗ retryable, or ✗! damage (another relation undone), from observations alone | innate contact-event grammar, fixed before the data are seen | 0 |
| set encoder (2 layers, d = 96) | learned | 0.16M |
| event policy: flow matching over 5-step chunks, conditioned on (g, θ) | learned | 0.10M |
| chunk critic Q_c: in-sample TD over chunks | learned | 0.08M |
| event forecast F_e(y, τ \| s, θ): 5-member ensemble; 3 outcomes × 33 duration bins + ∞; Venn-Abers calibration on a held-out 5% of the training split | learned, failures included | 0.21M |
| end-state model (mixture density) | learned | 0.04M |
| markers (≤64, within the episode) and calibration scores (≈20k) | counted | 0.02M |
| emotion readings, planner, parking and commute tests | innate, generic; settings derived | 0 |
| **total, memories counted** | | **≈0.61M** |

**In code:**
- The step `info` dict, which carries qpos and privileged keys, never reaches the mind.
- Data are loaded with `add_info=False`.
- A grep test and a code review forbid four things in MU-F code:
  - task or environment ids;
  - oracle classes;
  - data-collection mode;
  - branches on obs_dim outside the tokenizer.
- One YAML serves every environment, and its hash is logged per run.

**Data:**
- **Play sets:** cube-double 1M, triple 3M, quadruple 5M, puzzle-4x6 5M.
- **Secondary track:** the -noisy triple and quadruple sets, whose closed-loop noisy oracle produces real retries.
- **No interaction** with the environment before evaluation.
- **Development goals** come from a declared generator: k-cycles, k-stacks, touching clusters, and boards stratified by press depth.
- **Octuple:** the quadruple model, zero-shot.

**Decisions after review:**

| decision | chosen | why |
|---|---|---|
| ICML scope | OGBench cubes and puzzle-4x6; the rest at NeurIPS | engineering time binds |
| objective | P(all goal relations by the deadline), the same everywhere | partial credit is a benchmark artefact |
| admissibility | pessimistic composition with ensemble disagreement; no κ_min | conformal bounds are marginal |
| abort | option interruption on the same forecast | a timeout is a straw man |
| memory | snapshot restored every episode | otherwise "the repeat" returns |
| compute | not charged; VOC and asking go to a NeurIPS real-time track | free thought cannot buy success |

## 4. The math, per part

**4.0 Forecast and composition.**
- **The forecast.** F_e(y, τ | s, θ) has outcomes y ∈ {✓, ✗, ✗!}, with τ in 33 bins plus ∞. It gives three readings:
  - p_e = F_e(✓);
  - d_e = F_e(✗!);
  - r_e, the success of the best retry from the predicted failure end-state.
- **Heterogeneous retries.**
  - Fit π_e ~ Beta(α, β) with mean p_e and the ICC ρ̂ measured in R0 and G1.
  - P(success within m attempts) = 1 − B(α, β+m)/B(α, β). The retry after f failures succeeds with α/(α+β+f).
  - This replaces 1 − (1−p)(1−r)^m, which overstates recovery whenever ρ > 0.
- **Plan score:** P̂(σ) = Pr[Σ_k T_k ≤ H_left]·Π_k(1 − d_k)·S_k(m_k).
  - T_k is convolved from the duration forecasts, with retries.
  - Every term uses lower-confidence values: p_lo = the Venn-Abers lower bound minus the ensemble's standard deviation.
  - Events that play never shows (lifting a covered cube, placing in mid-air) get a low p_lo and are avoided. This is offline-RL pessimism, and the paper calls it that.
- **Validation, not a certificate.**
  - The simulation lemma, |P̂ − P| ≤ Σ_k(ε_k + η_k), needs TV bounds at every state, which calibration error cannot check. At realistic ε of 0.05–0.15 it is vacuous for 5 or more events.
  - So composition is checked directly:
    - reliability diagrams of P̂(σ) for 1–4-event chains, branched from 200 saved states;
    - the Brier skill score;
    - the coverage of p_lo on MU-F's own rollouts.
  - A TV test would need ≥1,000 rollouts per start, because a perfect forecast scores 0.128 at 200.

**4.1 Emotion: readings of the forecast.** These are known quantities, cited as such. Two claims are made: together the readings are necessary, and their settings are derived rather than tuned.
- **Valence:** μ_t = E[min(T, H_left)] under the current plan, and δ_t = μ_{t−1} − 1 − μ_t. Capping T keeps μ finite. If the forecast is right, δ_t is a martingale difference.
- **Frustration** is evidence plus a stopping rule.
  - Evidence: S_t = max(0, S_{t−1} + ln f_✗(δ_t)/f_✓(δ_t)).
  - Stopping: interrupt when P̂(✓ | s_t, elapsed)·P̂(rest) < max_σ′ P̂(σ′ | s_t) − c_switch. This is option interruption (Sutton, Precup & Singh 1999), with no tuned threshold.
  - No optimality is claimed, because the increments are dependent. The "2.04×" claim is withdrawn.
  - Delay against false aborts is measured per failure type, against three detectors: a tuned timeout, a tuned threshold on p̂, and a FIPER-style detector.
  - A gain is pre-registered only for stall-type failures, because every detector sees a drop at once.
- **Gut:** a* = argmax over K samples of E_{δ∼N(0,Σ)} Q_c(s, a+δ).
  - Σ = Σ_exec (estimated from play) + ζ_t·Σ_model, kept within the data's support.
  - Caution updates ζ_t ← ζ_t + η(z_t² − 1).
  - Without smoothing, this is IDQL or V-GPS re-ranking. The smoothing is the claim, and its flips should sit at basin edges.
- **Markers:** p̃(θ) = (κ₀·p̄(θ) + Σ_i w_i·y_i)/(κ₀ + Σ_i w_i), with κ₀ the ensemble's effective sample size.
- **Fear:** Π(1 − d_k) inside P̂. An extra λ term would count damage twice.
- **Self-calibration (C5).** Five settings are derived: the interruption margin, the pessimism level, the scale of Σ, the damage weight and κ₀. Each must score within 2 points of the best of a 5-point development sweep (TOST). The test applies only where the sweep spans more than 4 points.

**4.2 Isomorphic thinking.**
- **Approximate symmetry.**
  - F and π see frames of the object and its support, the k nearest neighbours and the absolute workspace position.
  - The arm's limits on reach and yaw break exact invariance, so Ravindran–Barto's Q*(s,a) = Q*(gs, ga) holds only approximately. G1 tests the workspace edges.
  - Support-relative frames pool all stack levels. Their lesion is exploratory, since the object-token baselines share the encoder.
- **Jump operators.** Both are declared innate. The ADR discloses that they were chosen after inspecting the public goals.
  - **J1 (parking):** an object may go to a free place that is not its goal.
  - **J2 (commute test):** if imagined press pairs commute and undo themselves, the planner searches press sets by meet-in-the-middle (8,192 evaluations on 4×6). It then orders the presses by a shortest tour.
  - **Both are compute claims.** They are reported as success-versus-compute curves against two searches: always-relaxed search, and breadth-first search with duplicate detection. The latter solves every 4×6 board within 1.7×10⁷ states.
  - **Where J2 is tested:** fresh random boards from 3×3 to 4×6, stratified by press depth. Its trigger rate on cubes is reported; it should stay silent there.
- **Preconditions** come from pessimism and are checked by the G3c probes. The fallback is pre-registered now: the declared support and solidity knowledge becomes a hard filter, logged with the failure that triggered it.
- **At NeurIPS:**
  - structure mapping;
  - a calibrated analogy bound (Castro & Precup 2010; Taylor et al. 2008);
  - schemas, tested against a C-MCTD-style state-keyed cache at equal memory.

  On OGBench each cube's goal is given by index, so these have nothing to choose.

**4.3 The parent (NeurIPS).**
- **The rule.** The child calls iff φ_t·(Ĉ_alone − Ĉ_parent) > λ_t. The parent acts for one event from the child's state, and the child writes it once.
- **DAgger is motivation only.** A repair costs u ≈ 18 chunks, so uTε = 7.2 against cloning's 16 (T = 40, ε = 0.01). The gain is 2.2×, not 20×.
- **Arms at equal parent effort:**
  - ThriftyDAgger on the same p̂ and call budget;
  - HG-DAgger;
  - RaC-style recovery;
  - a data-matched child;
  - a full-data child.
- **The test:** parent steps per point of success. The child is evaluated alone, on goals never used online.
- **Novelty** is claimed only for pricing by repair time and the one-shot write. On offline OGBench the parent is not necessary.

**4.4 Necessity: flip accounting and pre-registered lesions.**
- **Flip accounting.** ΔJ = E_{π_full}[Σ_t 1{flip_t}·A^{lesion}].
  - P_flip is logged.
  - E[A | flip] comes from branching both choices from saved MuJoCo states.
  - The flips must sum to the measured lesion within its CI.
- **Design.**
  - Every lesion is a switch at evaluation time on the same network, paired by common random numbers.
  - Over 8 seeds × 750 rollouts the paired SE is 0.24–0.79 points, so 1–3-point effects are detectable at α = 0.01 with power 0.8.
  - Each arm is the strongest conventional counterpart, tuned on development goals with the same budget.
- **Ranges** are 10–90% intervals from `mc_revised.py` across the gate scenarios. "Guess" means not computed.

| claim | lesion or control (same information) | predicted Δ, quadruple (points) | status |
|---|---|---|---|
| C2 failure branches | STAP-style Π p_k (no r_k, d_k, τ); same events, data, executor; re-planning on | −1 to −6 (guess) | confirmatory |
| — | NSRT-style: binary feasibility, deterministic effects | −3 to −15 (guess) | exploratory |
| C3 forecast over decomposition | MU-F's planner with a SHARSA executor whose value is p_k | MU-F ahead by 2–12 (guess) | confirmatory |
| C4 fast emotion, whole | abort by a threshold on p̂; tabu or Thompson retry (the stronger on development); plain argmax; d_k = 0 | −3 [−6, −1] (scenario medians −2.7 to −4.3); triple −1.5 to −3.6; octuple −2 to −7 | confirmatory |
| dose-response | the same, with first-try success lowered by 0.05 / 0.10 / 0.15 | −3.4 / −4.4 / −4.7 | exploratory; noisy vs play is the real test |
| each reading alone | the four above, singly | gut −1 to −2; frustration −0.1 to −0.7; markers −0.3 to −0.9; fear ≈0 | exploratory |
| C5 self-calibration | derived setting vs the best of the sweep | within 2 | confirmatory (equivalence) |
| re-planning | the same factorization, open loop | −15 to −18; −50 to −66 under perturbation | reference |
| isomorphic | absolute frames; J1 and J2 vs generic search | −2 to −8 (guess); compute ratios | exploratory |
| parent | — | ≈0 offline, by construction | NeurIPS |

**Honest reading:** the fast emotion is necessary but small on play data (about 3 points), and larger where failures are common. Most of the margin over flat RL comes from decomposition plus re-planning, which reviewers will credit to the architecture.

## 5. Benchmarks

**The standard-data frontier** (points):

| task | value-based ([QSO](https://arxiv.org/abs/2610.12135) Table 2; 4 seeds) | compositional planners, their protocols | MCTD-Replan ([Table 2](https://arxiv.org/abs/2502.07202)) |
|---|---|---|---|
| cube-double | DSHARSA 80 [75, 84] | C-MCTD 100 ± 0; RCD 85; CDGS 78 | 78 ± 11 |
| cube-triple | QC 23 [19, 27]; QSO 22 | C-MCTD 75 ± 12; RCD 60; CDGS 60 | 40 ± 21 |
| cube-quadruple | QSO 4 [4, 5]; OGBench's baselines 0 | C-MCTD 82 ± 11; RCD 55 | 24 ± 8 |
| puzzle-4x6 | QSO 18 [15, 22]; DQC 16 | — | — |

**About these rows:**
- **C-MCTD:** play data, a 500-step planning horizon, and 5 tasks × 10 seeds (stated for the paper as a whole). Its designed parts:
  - one-cube-at-a-time guidance;
  - scripted macro-actions;
  - four hand-written rules for a valid plan: no motion of several objects, no unstable mid-air placement, no collisions, no grasping an obstructed cube;
  - a plan cache.

  Its episode limit is UNVERIFIED.
- **RCD:** 2000-step episodes, 20 episodes × 5 seeds (its Table 8, as the feasibility review checked).
- **HECRL:** zero-shot from 3 cubes to 4, 5 and 6 at 65.3, 49.0 and 25.7, on its own PPP-Cube tasks ([ICLR 2026](https://arxiv.org/abs/2602.02722)).
- **More data:** DQC reaches 98 and 92 on triple and quadruple with 100M. DQC and SHARSA reach 34 on octuple with 1B.
- **Oraclerep matters.** DQC scores 96 on puzzle-4x5 at 3M with oraclerep (R1), against ≤24 in QSO's runs. There is no oraclerep number for 4x6 (UNVERIFIED).

**The ICML set.** State observations, oraclerep goals, and the official protocol: 8 seeds × 5 goals × 50 rollouts × 3 final checkpoints.

| environment (data, step limit) | MU-F, gate mixture: median [10, 90] | if G1 and R0 pass | tier-A bar |
|---|---|---|---|
| cube-double (1M, 500) | 89 [69, 96] | 96 [93, 97] | sanity check |
| cube-triple (3M, 1000) | 88 [63, 96] | 96 [93, 97] | ≥85 |
| cube-quadruple (5M, 1000) | 80 [49, 93] | 93 [90, 95] | ≥ max(re-run C-MCTD, 82) + 8 |
| triple and quadruple, -noisy | within ±10 of play (guess) | — | exploratory |
| puzzle-4x6 (5M, 1000) | 70–95 (guess) | — | ≥ the best oraclerep re-run |
| cube-octuple (zero-shot; 1500, verified) | 10–50, central ≈25 (MC 31 [10, 59], discounted for out-of-distribution clutter) | 51 [33, 68] | none; run once |

**Notes on the table:**
- **Puzzle.** The guess assumes presses succeed ≥97% of the time within ≤33 steps. Even so, the 24-press goal uses 720–864 of its 1000 steps.
- **Mixture weights** are subjective:

  | scenario | weight |
  |---|---|
  | G1 and R0 both pass | 0.30 |
  | G1 passes, R0 fails | 0.15 |
  | G1 fails | 0.55 |

- **The tail is discounted.** The simulator omits three things: quadruple task 3's interpenetrating start, label errors, and post-failure states that play never shows. On the system's merits, P(tier A) ≈ 0.15–0.25 and P(quadruple ≥ 75) ≈ 0.4–0.55; §9 folds in the schedule.

**The tier rule, pre-registered now and applied on Dec 20.** It uses the projected score on development quadruple, over the generated suite.

| tier | projected score | headline |
|---|---|---|
| A | ≥88 | composition: beating the best standard-data planner under a stricter protocol, with no scripted primitives |
| B | 75–88 | frontier composition under the official protocol with fewer designed parts, plus robustness, self-calibration, one configuration, speed and data scaling |
| — | <75 | the fallback of §9 |

**Secondary evaluations** (every method, the same seeds):
- **Perturbation.** At a random step in [0.15H, 0.5H], one finished cube moves to a free spot on the table. Predicted: MU-F keeps ≥0.9 of its success (MC 0.98–0.99), while the open-loop control falls from 74 to 24.
- **Data scaling.** Quadruple with 0.5, 1, 2.5 and 5M, against DQC at 100M.
- **MU-F under the planners' protocol:** 2000 steps, 20 episodes × 5 seeds.

**Fairness.**
- **Planners:** C-MCTD (or MCTD) and RCD (or CompDiffuser) are re-run under both the official protocol and their own, if their code runs. Otherwise their published rows are flagged.
- **Structure-matched rows:**
  - HECRL;
  - object-token SHARSA and GCIQL on oraclerep, plus a variant with time to go;
  - the STAP-style, NSRT-style and SHARSA-hybrid controls in our stack;
  - MU-F's executor under the scripted planner, as a diagnostic only.
- **Flat baselines on oraclerep** (DQC, SHARSA, GCIQL; n-step on the puzzle) go in a separate table. Full-goal rows are context only.
- **Equal tuning:** ≥8 configurations × 2 seeds per method, on the same development goals and under the same selection rule, with GPU-hours reported.
- **Designed-components ledger** (one column per method):
  - MU-F: slots, the grammar, the goal split, the time limit, J1 and J2, and the filter if G3c fails;
  - C-MCTD: macros, rules, guidance, cache;
  - RCD: segment counts per task;
  - DQC: hyperparameters per environment.
- **Same information:** only the observation vector, with no success flag. The held object is found by co-motion, because the pad-force scalar also fires on the table.

**Metrics.**
- **Primary:** OGBench's per-seed mean over the 5 goals, as mean ± std with BCa or t CIs over seeds.
- **Secondary:**
  - the IQM over seeds of that mean;
  - per-goal tables;
  - the generated lockbox (≥200 goals per environment, ≥50 per structure class, × 10 rollouts × 8 seeds), scored per class.
- **Tests:** paired, with Holm correction over C1–C4 and TOST for C5.
  - C1 is MU-F against the best re-run structure-matched baseline on quadruple, official plus generated goals.
  - A pooled IQM is never set against a published mean.

**The NeurIPS set (May):**
- **CausalWorld:**
  - Grip regulation is learned as a funnel action, or declared innate for every body with a lesion.
  - Under P(all relations), the +0.15–0.18 stacking2 "fear" gain vanishes.
  - The 12 protocols are primary, with a fresh lockbox and lives resampled.
- **ML45:** labelled contaminated, with standard seeds and no repeat. An untouched suite carries the few-shot claim.
- **LIBERO-RECOVER and LIBERO-PRO, ported to state:** two same-state baselines, a Diffusion Policy with the "Combined" recovery data and a failure detector trained on labels. VLA rows are context only.
- **Also:**
  - the parent (§4.3);
  - schemas, analogy, VOC and mood, in a real-time track;
  - a continual track whose baselines get the same online steps;
  - octuple on 10M, with DQC and SHARSA re-run on the same data.

## 6. The build plan, Nov 23 to Jan 26

| week | build | gates (pass / fail) |
|---|---|---|
| 1 (Nov 23–29) | ADR; doc corrections; box with pinned MuJoCo and dm_control, separate JAX and PyTorch environments, a full save/restore with a unit test; data (play, noisy); baseline code audit (C-MCTD, MCTD, RCD, CompDiffuser, HECRL) | **R0, drop test (CPU, minutes):** OGBench's CubeMarkovOracle in data-collection episodes, with 300 forced drops and 100 stack placements offset 2–3 cm. Record recovery within 200 steps, damage, unrecoverable cases and the retry ICC, and save every post-failure state. Pass: κ̂ ≥ 0.5 and ĉ ≤ 0.15, an upper bound for learned policies. **G0:** labels from observations agree ≥90% with 100 regenerated episodes that log the oracle's targets (audit only); ≥100 failures per pooled family, or else graded labels; press duration and wrong-press rate. **G0b:** GCIQL on cube-double gives 40 ± 5 |
| 2 (Nov 30–Dec 6) | encoder, flow policy with chunk critic, forecast, end-state model | **G1-lite (Dec 2, ~3 GPU-h):** first-try and retry success from R0's states. **G1 (Dec 6):** 200 trials per type: table; onto 1-, 2- and 3-stacks; from a stack top; a neighbour within 4.5 cm; post-failure; workspace edges. Pass: table ≥0.88, others ≥0.80, retry ≥0.5. **G2:** Brier skill ≥0.3; chain reliability within 0.05 per decile. **Refit the MC and pre-register the predictions on Dec 6** |
| 3 (Dec 7–13) | planner, re-planning, interruption, markers, damage term, parking, J2, puzzle | **G3a (CPU):** ≥95% of 100 abstract problems solved; without parking, only the cycles fail. **G3b:** development triple ≥60, quadruple ≥50. **G3c:** p_lo rejects ≥95% of covered-cube lifts and mid-air placements and admits ≥90% of in-distribution events; otherwise the innate filter applies |
| 4 (Dec 14–20) | flips and branching; sweeps; fair lesion arms; perturbation; hybrid and in-stack controls | **G4:** P(finish \| first try failed) ≥0.5; fair emotion lesion ≥2 points, with a paired CI excluding 0; C5 holds on development; development puzzle ≥50. **Dec 20: tier decision.** Go NeurIPS-first if G1 or R0 failed and quadruple projects below 75 |
| 5 (Dec 21–27) | contingency; baselines run under equal tuning | **one YAML frozen Dec 27 for every environment** |
| 6 (Dec 28–Jan 3) | baselines finish; MU-F under the planners' protocol | **G5:** reproduced baselines fall within published CIs, or are flagged |
| 7 (Jan 4–10) | generate the lockbox goals from the beacon's Jan 4 pulse; run the lockbox once (official and generated goals, play and noisy, perturbation, octuple) | — |
| 8 (Jan 11–17) | lesions on the lockbox; flip decomposition; CIs; figures | — |
| 9 (Jan 18–26) | writing: abstract Jan 21, paper Jan 26 | — |

**Cut order if behind:** the noisy track first, then data scaling, perturbation, octuple and the puzzle. After that, NeurIPS.

| compute | GPU-h | CPU core-h |
|---|---|---|
| MU-F development (with R0 and G1) | 260 | 1,500 |
| MU-F declared runs (4 sets × 8 seeds; noisy × 4; data scaling) | 130 | 300 |
| evaluation arms, perturbation, octuple, planners' protocol, branching | 80 | 1,100 |
| flat and object-token baselines on oraclerep | 310 | 500 |
| equal tuning budgets for the baselines | 150 | 150 |
| compositional planners at both step limits (≤100 episodes per task and seed) | 300–600 | 400 |
| HECRL, if its code runs | 80 | 100 |
| contingency (20%) | 260–320 | 800 |
| **total** | **≈1,570–1,930** | **≈4,850** |

**Time and cost.**
- This is about 16–20 days of 4 lent GPUs over weeks 2–8.
- Rented, it would cost $790–2,900, plus $100–250 of CPU.
- Engineering time, not GPUs, is the constraint: weeks 2–4 hold about 4–6 person-weeks of work after the cuts.

**Where it runs.**
- **Mac:** unit tests of seconds only:
  - segmentation on synthetic traces;
  - beta-binomial composition;
  - the planner on abstract problems;
  - the reset and grep tests.
- **Box:** everything else.
  - W&B is on, with one `wb_stream.py` per stage.
  - Run at most 4 heavy processes, and avoid host 81.166.173.12.
  - Pull models and records after each stage.

## 7. What to delete, replace and keep

Paths are in `Step 1/step1/external/` unless noted.

**Delete:**
- `cw_judge.py`.
- In `cw_think.py`:
  - `subgoals()` (478–509);
  - the phase machine (536–652);
  - the relay reflexes in `_feel` (962–1073);
  - the height clip (804–809);
  - `LIFT_GUIDE` (932–941) and `PLACE` (625–637);
  - `holding_is_the_task` (135–138);
  - reaching only from home (452, 798–802).
- The 89 `MU_*` switches; `mw_motor.py:131–151`.
- The privileged senses in `mw_see.py:61–73` and `mw_pool.py:111–135`.
- The fractional-success valuation in `Step 1/scripts/cw_practice5.py`.

**Replace:**

| current | replacement |
|---|---|
| `mu_gut.py`'s kernel bandit | the forecast and markers (the bandit stays as a baseline) |
| the GRU that never runs (`cw_mind3.py`; `Affect` in `cw_mu4.py`) | `mu_feel.py` (the GRU becomes a comparison arm) |
| row copying (`cw_gut.py:209–247`, `mu_parent.py`, `mw_parent.py`) | the call rule and recovery answers (NeurIPS) |
| `mw_grammar.py`'s verbs | the learned event policy (NeurIPS) |
| `mw_repeat.py` | a comparison arm |
| `cw_mu.py`–`cw_mu4.py` | archived (`TouchMemory` stays as the in-episode write) |

**Keep and retarget:**
- `cw_objects.py` and `mw_objects.py` become the tokens.
- `mw_jump.py` holds J1 and J2, and `mu_probe.py` with `mw_probe.py` runs J2's imagined tests.
- `cw_objplan.py`, `mu_story.py` and `mw_relate.py` wait for NeurIPS.
- The simulators and gate scripts stay.

**New:**
- `og_env.py`: wrapper, tokens, inferred sizes and buttons, snapshot restore.
- `og_events.py`.
- `og_state.py`: full save/restore of qpos, qvel, act, ctrl, mocap, time, goal and buttons.
- `mu_funnel.py`, `mu_feel.py`, `mu_plan.py`.
- `og_goals.py`.
- `og_eval.py`: the official protocol, perturbation, common random numbers.
- `flips.py`.
- `tests/test_rules.py`.

## 8. Corrections to make in the docs now

**Done on 2026-11-23 (OBS 5.293).** Six agents checked every item against the code and the saved results, and the confirmed parts were applied, with fixes:
- items 1–6 and 10 went into `README.md` and `docs/ICML2027_PLAN.md`. PV2 is quoted with the worlds interval [0.333, 0.377]; the lives interval, about [0.24, 0.46], is in OBS 5.293. ML45's test set was measured on 14 occasions;
- item 7 is in the plan's banner and in OBS 5.293;
- items 8 and 9 are in ADR-E88.

The original list follows.

1. **README line 59 and the status table:** lead with PV2, 0.355 [0.242, 0.459], below SAC's 0.376 and the 12-protocol best-of-9's 0.400. Label 0.430 and 0.451 as per-task tuning outside the rules.
2. **README, "Emotion grown from a body":** the declared configurations run a 40-step stall timer and a kernel bandit, not the GRU.
3. **Parameters (plan lines 18, 66, 105):** count the memories (gut ≤20k, motor gut ≤60k, judge 1,536 per task). Drop the unused 280k "emotion committee".
4. **README line 45 and plan line 169:** practice is valued by fractional task success, and the judge is keyed by task name.
5. **ML45:**
   - 0.847, 0.817 and 0.749 rest on the repeat and on a test set measured at least 12 times.
   - MU's own way scores 0.492 (0.560 with objects moved).
   - The +0.323 and +0.436 leads are against 3-seed re-runs, not against RL²'s 36.8 ± 13.9 or MAML's 32.4.
6. **Plan lines 409 and 578:** Meta-World's depth comes from `mj_ray` on the true geometry, and its contact forces from MuJoCo.
7. **OBS 5.292 §7 and plan line 21:** "near zero" holds only for value-based methods. Add C-MCTD 75/82, RCD 60/55, MCTD 78/40/24 and HECRL, and retire the gate "cube-double ≥ 40".
8. **A new ADR for MU-F supersedes ADR-E58.** It records that CausalWorld lockbox worlds 0–399 were spent on 8 declared runs, and it makes CIs with lives resampled primary.
9. **The same ADR discloses that the official OGBench goals were inspected** (the MC encodings, `lightsout.py`) before J1 and J2 were chosen. So those goals are a standard table, not a lockbox.
10. **Withdraw** "certified", "first affect that buys success", "not trained on task reward" and "2.04× faster". **Record** the memory reset and the single objective, P(all relations).

## 9. Risks and fallbacks

| risk | P (judgment) | signal | response |
|---|---|---|---|
| weak retries (R0 fails, or high ICC) | 0.3–0.5 | Nov 29 | refit; quadruple ≈ 83 [76, 88], i.e. tier B; octuple out of the paper |
| rare-event skills below 0.80 (3-stacks, clutter) | 0.45–0.6 | Dec 6 | critic already in; support-relative frames; graded labels; noisy data; then tier B or C |
| wrong failure labels (<90% agreement) | 0.2–0.35 | Nov 29 | graded end-pose labels; positive-unlabelled learning |
| preconditions do not emerge | 0.3–0.5 | Dec 13 | the pre-registered filter, shown in the ledger |
| C-MCTD not beaten by 8, or its code does not run | 0.6–0.8 | Dec 20 | tier-B framing; published rows flagged |
| null fast-emotion lesion | 0.2–0.35 | Dec 20 | report it; emotion's claim moves to recovery-heavy suites at NeurIPS; tell Dawit |
| strong oraclerep DQC on the puzzle | 0.4–0.6 | Dec 27 | the puzzle shows one configuration; J2 stays a compute claim |
| schedule slips (holidays; tuning rounds for the contact skills) | 0.5–0.65 | weekly | the cut order; NeurIPS-first on Dec 20 |
| "TAMP with learned success models" | high | review | the ledger, the in-stack STAP- and NSRT-style controls, the hybrid; claims limited to §1's three |

**Overall (judgment):**
- P(complete ICML deliverable by Jan 26): 0.3–0.45.
- P(tier A): 0.1–0.2.
- P(at least tier B): 0.25–0.4.
- P(NeurIPS-first): 0.35–0.5.

**Fallback ICML paper:** "Felt funnels: composition and recovery from reward-free play". It reports:
- the cube results that passed;
- the recovery law, with measured p, r, m and ICC;
- flip accounting, checked against the measured lesions.

If that is not ready by Dec 27, everything goes to NeurIPS, and the CausalWorld ceiling analysis goes to an ICML workshop. The designed MU is no fallback, because it breaks Dawit's rules.

## 10. The three things to do first, this week

1. **Pre-register (Mac, writing only).** Write a new ADR, then make the ten corrections of §8. The ADR fixes:
   - the innate list (slots, event grammar, goal split per object, time limit, J1, J2, the fallback filter);
   - the outcome definitions;
   - the reset and the wrapper;
   - the one YAML;
   - the metrics, tests, tiers and cut order;
   - the goal generator and the beacon rule;
   - the lesion arms of §4.4.
2. **Measure recovery and labels (box; CPU plus about 5 GPU-h).**
   - Install OGBench with pinned versions.
   - Run R0, G0 and G0b.
   - Test the save/restore.
   - Audit the baselines' code and step limits.
3. **Gate the event skill (box; about 10–20 GPU-h).**
   - Build `og_events.py` and `mu_funnel.py` with the chunk critic from the start.
   - Run G1-lite by Dec 2, and G1 and G2 by Dec 6.
   - Together with R0, this go/no-go sets the tier and the predictions.

**Scripts** (seconds of CPU in the `ml` environment; their priors are stated inside; run `mc_mix.py` from its own folder):
- `Step 1/scripts/mu_f_plan/mc_revised.py`: the fair lesions, perturbation and dose-response.
- `Step 1/scripts/mu_f_plan/mc_mix.py`: the gate mixture.
- `Step 1/scripts/mu_f_plan/law_and_power.py`: the recovery law, lesion power and the Wilson bounds.


## Changes from review

**Novelty review**
- **N1 [fatal] C-MCTD, MCTD and HECRL missed; bars too low. Accepted.**
  - Verified: C-MCTD's 75 ± 12 and 82 ± 11 and its designed parts; MCTD-Replan's 78/40/24; HECRL's 65.3/49.0/25.7.
  - All three are queued for re-runs or flagged in the main table.
  - Tier A = quadruple ≥ max(re-run C-MCTD, 82) + 8 and triple ≥ 85, with the ledger and the Dec 20 rule (projection ≥ 88).
- **N2 [major] The emotion readings are renamed known quantities. Accepted.**
  - Dropped "not trained on task reward" and "first affect".
  - Broekens and Moerland are cited.
  - The claims are now necessity (C4) and derived settings within 2 points of tuned ones (C5).
- **N3 [major] Funnels have prior work. Accepted.**
  - Only the combination is claimed: an event model over three outcomes and their durations, learned from unsegmented play and driving re-planning.
  - The STAP-style and NSRT-style controls use the same events and data. They are built in our stack so that only the scoring rule differs.
  - The r_k, d_k and τ terms are lesioned (C2).
- **N4 [major] Use structure-matched rows, hybrids, noisy data, scaling and a ledger. Accepted, except the +10 margin** over the SHARSA-executor hybrid, which no estimate supports.
  - That comparison becomes a superiority test (C3), guessed at +2 to +12.
  - Flat rows go to a separate table.
- **N5 [major] Lesion against the strongest alternatives; drop parts under 5 points. Partly accepted.**
  - Accepted: fair arms, generated suites, and moving J2, schemas, the certificate and the parent out of the ICML confirmatory set.
  - Rejected: dropping the whole fast-emotion lesion for being under 5 points. Paired evaluation with common random numbers detects 1–3 points, and Dawit's rule asks for "where predicted", not for a size.
- **N6 [major] The parent looks like ThriftyDAgger or RaC. Accepted.**
  - The parent moves to NeurIPS, with equal-effort arms and teacher-effort curves.
  - Novelty is limited to repair-time pricing and the one-shot write.
- **N7 [major] Memory persists across evaluation rollouts. Accepted.**
  - A frozen snapshot is restored, hashed and unit-tested at every episode.
  - A continual track goes to NeurIPS, with baselines given the same steps.
- **N8 [major] The lockbox was contaminated. Accepted.**
  - Disclosed in the ADR.
  - The lockbox is now a generated suite of ≥200 goals per environment (≥50 per structure class). Its generator is frozen Dec 27 and seeded by the beacon pulse of Jan 4.
  - The official goals form the standard table.
- **N9 [minor] Say "calibrated", not "certified". Accepted.**
  - Pessimistic Venn-Abers scores with ensemble disagreement, labelled marginal.
  - Coverage is measured on MU-F's own rollouts.
  - Castro & Precup and Taylor et al. are cited for the analogy bound (NeurIPS).
- **N10 [minor] CUSUM is claimed beyond its assumptions. Accepted.**
  - Optimality and "2.04×" are withdrawn.
  - Delay and false-abort curves are measured per failure type.
  - A gain is claimed for stall-type failures only.
- **N11 [minor] VOC. Accepted.** "Fixed compute" leaves the success lesion. VOC and mood go to a NeurIPS real-time track, with Pareto curves.
- **N12 [minor] Search distilled into memory has prior work. Accepted.** "First" claims are dropped. Schemas are tested at NeurIPS against a C-MCTD-style cache at equal memory.
- **N13 [minor] OGBench makes an ML paper, not a robotics one. Accepted.** ICML is framed as composition and recovery from reward-free play. Robotics claims go to NeurIPS or CoRL.

**Rules review**
- **R1 [fatal] Persistent memory is "the repeat" again. Accepted.**
  - All run-time state is restored per episode and hashed.
  - A whitelist wrapper passes only the observation, the oraclerep goal and the time to go.
- **R2 [fatal] The isomorphic lesions do not isolate isomorphic thinking. Accepted.**
  - No claim of success-necessity at ICML.
  - J1 and J2 are reported as declared operators, with success-versus-compute curves against always-relaxed search and duplicate-detecting BFS.
  - J2 is tested on fresh 3×3 to 4×6 boards, and its silence on cubes is reported. Scene's lock buttons are out of scope. Provenance is disclosed.
  - The confirmatory structure-mapping and schema test moves to NeurIPS.
- **R3 [major] The emotion lesions were straw men. Accepted.**
  - New arms: threshold-on-p̂ abort, tabu or Thompson retry, plain argmax and d_k = 0, each tuned with the same budget.
  - The predicted quadruple loss is now −2.7 to −4.3 (it was −18).
  - G4 needs ≥2 points with a paired CI excluding 0.
- **R4 [major] Use oraclerep. Accepted.**
  - MU-F is declared an oraclerep method.
  - DQC, SHARSA and GCIQL (and n-step on the puzzle) are re-run on oraclerep and as object-token variants.
  - Full-goal rows are context only.
- **R5 [major] The parent is decorative. Accepted.**
  - The plan says plainly that the parent is not necessary offline.
  - The NeurIPS protocol adds HG-DAgger, ThriftyDAgger, and cloning on the same parent steps.
  - The child is evaluated alone on unseen goals, and parent steps are counted.
- **R6 [major] The official goals cannot be the lockbox. Accepted**, with the fix of N8; seeds are drawn after the freeze.
- **R7 [major] A pooled IQM inflates. Accepted.** The primary metric is OGBench's per-seed mean over the 5 goals; the IQM over seeds is secondary.
- **R8 [major] Priors were hidden. Accepted.**
  - Sizes and button positions are inferred from play.
  - Slots, the time limit and the per-object goal split are declared innate.
  - The baselines get a time-to-go variant, and the NSRT-style and hybrid controls get the same priors.
  - The headline says "with declared object-level priors".
- **R9 [major] Failure labels need an intent. Accepted.**
  - Intent = the release point, with outcomes defined from observations before the data are seen.
  - `add_info=False`; oracle classes and data-collection mode are grep-banned.
  - Labels are audited against 100 regenerated episodes.
- **R10 [major] Tuning budgets were unequal. Accepted.**
  - Every method gets ≥8 configurations × 2 seeds, with GPU-hours reported.
  - The planners run under both protocols, and MU-F also runs under theirs.
- **R11 [major] (NeurIPS) Fear rested on fractional scoring; grip coupling came after watching failures. Accepted.**
  - One objective everywhere: P(all relations by the deadline). The stacking2 gain is withdrawn.
  - Grip is learned in the action space, or declared innate for every body, with a lesion.
- **R12 [major] (NeurIPS) VLA numbers are the wrong bar, and ML45 is contaminated. Accepted.**
  - The bars are same-state baselines.
  - ML45 is labelled contaminated, and an untouched suite carries the claim.
- **R13 [minor] One freeze. Accepted.**
  - One YAML is frozen Dec 27 for every environment and hashed.
  - The code is reviewed for branches on the environment.
  - No task or environment id reaches the mind.
- **R14 [minor] Retrieving θ is hidden memory. Accepted.**
  - θ comes from the parametric policy only.
  - The calibration scores are counted.
  - Calibration uses a held-out 5% of the training split.
- **R15 [minor] Octuple's baseline. Accepted.**
  - The 1500-step limit is marked verified.
  - Object-token baselines trained on quadruple's 5M are the same-data comparison; 34 and 30 are context only.
- **R16 [minor] Conformal scores do not flag out-of-distribution events. Accepted.**
  - Ensemble disagreement enters p_lo.
  - The G3c probes run by Dec 13.
  - The general fallback filter is pre-registered.

**Feasibility review**
- **F1 [major] Recovery is the riskiest assumption. Accepted.**
  - R0, the drop test, runs in week 1, and G1-lite retries run by Dec 2.
  - Beta-binomial retries with the ICC go into P̂.
  - The MC is refit before the Dec 6 pre-registration. Weak recovery gives quadruple ≈ 83 [76, 88].
- **F2 [major] Rare events need their own gate. Accepted.**
  - G1 runs per type with Wilson bounds, and the critic is in from the start.
  - Failures are pooled into four families, or graded labels are used.
  - Goals come from a declared generator.
- **F3 [major] The scope exceeds the engineering time. Partly accepted.**
  - Accepted: the parent, schemas, J3, analogy and VOC move to NeurIPS; the freeze moves to Dec 27; the gates are ordered by leverage.
  - Rejected: cutting octuple. It stays as a run-once stress test with no bar, because it costs only evaluation.
- **F4 [major] The conformal, Lemma 1, TV and ECE claims were wrong. Accepted.**
  - "Certified" is withdrawn.
  - Composition is checked with branched reliability diagrams, and the Brier skill score replaces ECE.
  - TV is tested only with ≥1,000 rollouts.
  - There is no κ_min, so MU-F never idles.
  - The 40ε comparison is dropped.
- **F5 [major] CUSUM's assumptions fail. Accepted.**
  - μ_t = E[min(T, H_left)].
  - Aborting uses option interruption.
  - The threshold-on-p̂ control is pre-registered.
  - The predicted effect is now −3, not −18.
- **F6 [major] Wipe memory between episodes. Accepted**, with the fix of R1 and N7.
- **F7 [minor] The planners' protocol and budget. Accepted.**
  - RCD's 2000-step protocol is noted.
  - The planners get 300–600 GPU-h, with ≤100 episodes per task and seed.
  - MU-F is also run under their protocol.
- **F8 [minor] DAgger's u is larger. Accepted.**
  - DAgger is motivation only (7.2 vs 16).
  - Call rates come from logs.
  - Teacher-effort curves are at NeurIPS.
- **F9 [minor] Re-ranking needs an action-conditioned forecast. Accepted.**
  - N = 251 is a numerical tolerance.
  - Smoothing stays within the data's support.
  - The chunk critic Q_c(✓ | s, a, g) is added, and θ flips are logged.
- **F10 [minor] The symmetry is only approximate. Accepted.**
  - Absolute position stays an input, and the workspace edges are tested.
  - Octuple's central forecast is ≈25 (10–50).
  - QAP goes to NeurIPS.
- **F11 [minor] Metrics and multiplicity. Accepted.** Per-seed 5-goal means, per-goal tables, and paired tests with Holm correction.
- **F12 [minor] OGBench details. Accepted.**
  - A pinned MuJoCo/dm_control pair for every method.
  - The held object comes from co-motion.
  - Save/restore is unit-tested.
  - JAX and PyTorch run in separate environments.
- **F13 [minor] VOC is decorative and fear double-counts. Accepted.**
  - VOC and mood leave ICML.
  - Fear is the damage factor inside P̂, with no λ.
  - The stacking2 break-even is corrected to 0.42, and that claim is withdrawn.
- **F14 [minor] J1 and J2 are declared operators, and the puzzle has a clock. Accepted.**
  - Both are reported as compute ablations of declared operators.
  - Press duration and the wrong-press rate are measured in G0.
  - The 720–864 steps of the 24-press goal enter the puzzle forecast.

## Open questions for Dawit

1. **May the ICML paper make narrower claims about the three parts?** At ICML it would claim:
   - the felt forecast (C2, C3);
   - a small but necessary fast-emotion effect (C4);
   - self-calibration (C5).

   Isomorphic thinking would appear only as compute savings plus the octuple stress test, and the parent would move to NeurIPS.

   *Recommended: yes.* Claiming more on OGBench would fail both review and your necessity rule. The full three-part claim needs choices OGBench lacks: structure mapping, the parent, and the price of thought.

2. **Should ICML be a gated attempt, with NeurIPS as the main target?** *Recommended: yes.*
   - Submit to ICML only if G1 and R0 pass, or if development quadruple projects to ≥75 by Dec 20.
   - If C-MCTD cannot be beaten by 8 points, accept the tier-B framing: frontier composition under the official protocol with fewer designed parts, plus robustness, self-calibration and speed.

3. **May MU-F use one objective, P(all goal relations by the deadline), on every benchmark?** This gives up the +0.15–0.18 stacking2 "stop after block 1" gain. That gain came from CausalWorld's partial-credit score, not from the mind. *Recommended: yes*, because grading by the benchmark's score breaks your rules.

4. **If preconditions do not emerge (G3c), may the declared support and solidity knowledge become a hard filter?** It would be disclosed in the ledger. It does what C-MCTD's hand-written rules do, but it is general and declared in advance. *Recommended: yes, pre-registered now.* It is general core knowledge, which your rules allow.

5. **Can you lend 4 GPUs for about 16–20 days of use, spread over Dec 1 to Jan 17 (1,570–1,930 GPU-h)?** The budget grew because the baselines now get equal tuning budgets and the planners are re-run. *Recommended: yes.* Otherwise, rent the GPUs ($790–2,900) or follow the cut order, which drops the noisy track and data scaling first.