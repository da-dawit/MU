# Functional Design Requirements (FDR) — IGEN emergent-affect line

What the system must do, precisely enough to implement and test against.
Companion to `docs/ADR.md` (why) and `docs/OBS.md` (what was observed).

---

## 0. Aim

Build an agent that develops emotion-like internal states on its own because
they help it act well in a world it can be hurt by, and use those states to
understand that world better. Keep IGEN's parent-child cooperative dynasty;
replace the hand-computed affect with a learned low-bandwidth message; put the
child under vulnerability, hidden regimes, and limited thinking time; test with
pre-registered criteria whether the message becomes slow, valenced, and
causally used, and whether removing the pressures makes it vanish.

---

## 1. Scope

**In:** new world (§2), bottleneck child with world model (§2, §3), parent
reading `z`, dynasty loop, pressure ablations (§6), emergence probes (§5),
MinAtar regression (S5).

**Out, for now:** language in the loop, multi-child social dynasties, real
robots, cross-task transfer beyond the regression check.

---

## 2. Entities and interfaces

**World (`EmergentWorld`, torch-batched).**
- `reset(seeds) -> obs`, `step(actions) -> (obs, r_ext, done, info)`, all
  batched over B envs, runnable on CPU/MPS/CUDA.
- Internal variables per env: energy (decays; replenished at sources), damage
  (from hazards). Extrinsic reward is a function of these, not a hand-placed
  scalar. Life ends at zero energy or max damage.
- Hidden regime variable (unobserved by the agent; logged in `info` for the
  experimenter): e.g. scarce/plentiful, safe/dangerous. Dwell times long
  relative to steps.
- Every pressure in §4 is a config flag.

**Child (`ChildEmergent`).**
- Recurrent actor-critic (GRU) + latent world model + bottleneck `z` (§3).
- Interface parity with `ChildLearnerPPO`: `update(vec, rng, knobs) ->
  (ep_returns, z_summary, info)`, `evaluate`, `snapshot`, `load`, so
  `run_dynasty` needs minimal change.
- Exposes the per-step `z` trace for analysis.

**Parent.** `igen_ppo` `ParentLearned` unchanged except input dim = `z` dim + 1
(generation fraction). Later: may choose the next world/regime instead of
knobs (not in first milestone).

**Dynasty.** `igen_ppo/.../training/generational.py` semantics: elitist warm
start, explore-then-consolidate, parent elitism.

---

## 3. The bottleneck `z` (the slot)

- Dimension: 4 (config).
- Slow: `z_t = (1 - a) * z_{t-1} + a * f(h_t)`, `a` in ~[0.05, 0.2] (config).
- Noisy: Gaussian noise of std `sigma` added before `z` is read by policy and
  parent (config). This is the bandwidth pressure.
- Conditions the child's policy and value heads; sent to the parent once per
  window.
- **No auxiliary loss defines `z`.** Only the task/cooperative objective
  trains it. (ADR-E02)
- Must be logged per step so §5 statistics can be computed offline.

---

## 4. Pressures (each a flag; ADR-E04)

| id | pressure | mechanism | ablation |
|---|---|---|---|
| P1 | vulnerability | energy decay, hazard damage, death | constant energy, no damage |
| P2 | bounded compute | planning steps cost energy/time; child picks depth | free, fixed depth |
| P3 | hidden regimes | unobserved regime switches with long dwell | single fixed regime |
| P4 | bottleneck | `z` small + noisy | parent reads full hidden state |

---

## 5. Pre-registered emergence criteria

Thresholds are to be fixed and written into OBS §3 **before** the first
sweep. Criteria are functional; none names a specific emotion.

- **C1 Slow and low-dimensional.** Lag-k autocorrelation of `z` is much
  higher than that of the action logits.
- **C2 Global modulation.** Mutual information I(z; a | o) is measurably
  above zero: same observation, different action depending on `z`.
- **C3 Valenced.** Some direction in `z` correlates with future return or
  homeostatic error above threshold, without having been trained for it.
- **C4 Appraisal-triggered.** `z` moves at regime switches, hazard
  encounters, and world-model error spikes (events known to the experimenter
  from `info`, not to the agent).
- **C5 Causal.** Clamping a `z` direction shifts behavior coherently (e.g.
  risk-taking); lesioning `z` (zeroing or shuffling) drops performance under
  the pressures.

Probe classifiers (prediction error, learning progress, danger proximity)
may be run **after** C1–C5, for interpretation only.

---

## 6. Ablation grid

- Pressures: all on; each one off; all off.
- Affect channel: learned `z` / hand-computed 8 signals (`igen_ppo`) / none
  (parent blind) / full hidden state (no bottleneck).
- World model: on / off.
- Minimum 5 seeds; 10 for any contested difference (lesson from `igen_ppo`:
  ~2-point effects against SDs of 1–5 need n=10).

---

## 7. Success criteria

- **S1** With all pressures on, `z` satisfies C1–C5.
- **S2** With P1 (vulnerability) off, C3 and C5 fail: nothing valenced
  emerges. (The negative control.)
- **S3** Parent reading learned `z` matches or beats parent reading the hand
  signals on extrinsic return and survival.
- **S4** After a regime switch, return recovers faster with `z` than without.
- **S5** MinAtar regression: the new child under the old dynasty is not worse
  than `igen_ppo`'s `igen_learned` on Breakout at equal budget.

---

### 7a. Revisions (dated)
- 2026-09-21 (sweep 1): S2 revised to a graded prediction: beyond-body components (C3 partial, C4 at
  latent events) are *larger* with vulnerability on than off, not absent without it.
- 2026-09-22 (sweep 2 batch 1): C5 redefined around state-dependent behaviors (food approach vs
  energy; hunger dependence removed by shuffling z). C2 sharpened to planes+body vs planes+body+z.
  B2 gains a behavioral part (P(move) before/after a switch into poor nutrition or high fragility).
  World v3 (ADR-E22) adds the decisions these tests need.

- **2026-09-27 (ADR-E38).** New capability requirement: the parent must be able to help a child whose
  world has changed *without being told it changed*. Measured as: learned world-shaping beats the best
  constant shaping (d > 0.8, 5 seeds) on deployed level in a world with per-child hidden meaning flips,
  conditional on gate G1 (oracle headroom > 3 sd). The parent's reward is the unshaped test phase after a
  washout update, never the shaped lesson. The child gains a belief-uncertainty input (math/05), used by
  no loss.

## 8. Metrics

Extrinsic return, survival time, time-to-recover after regime switch, and the
C1–C5 statistics. All reported mean ± std across seeds; raw and aggregated
JSON as in `igen_ppo`.

---

## 9. Protocol

Local smoke test at tiny budget (Mac, conda env `ml`) → Vast.ai sweeps.
Every reported run logs config, git commit, hardware, wall-clock. Negative
results logged with the same care as positive ones.

---

## 10. Constraints

Single developer. No owned GPU (rentals for sweeps). Integrity rules from
`igen_ppo/docs/FDR.md` §11 carry over unchanged: no fabricated or hard-coded
results, baselines tuned in good faith, honest negative reporting.

---

## 11. Technical spec, milestone 1 (revised 2026-09-21 after E11–E13)

**World and body (ADR-E14).** `B` torch-batched 10x10 grids. Planes: agent, food,
hazard, wall (later: pushable object). The agent has a body: K=4 perimeter contact
sensors (type: none/wall/food/hazard; intensity), a graded hazard-proximity channel
(warmth), proprioception (last action), and per-side localized damage. Interoception
`(e, d_1..d_K)` is appended to the observation. Energy decays `delta` per step, +food
on contact; hazard contact injures the touched side. Injury acts on capacity (ADR-E15):
movement on side k fails with prob `p_fail * d_k`, sensor noise on side k rises with
`d_k`, energy drain rate is `delta * (1 + c_heal * sum d_k)`, and `d_k` decays only
while resting. A fixed withdrawal reflex fires on hazard contact (move away; actor may
override after `t_reflex` steps); config flag so it can be ablated. Reward is drive
reduction, `r_t = D(h_t) - D(h_{t+1})`, with `D = w_e (1-e)^2` under
`pain_grounding: capacity` (default) and `+ w_d sum_k d_k^2` under `penalty`/`both`. Death
(e=0 or any d_k=1) ends the life AND deducts from the generation's update budget, so
it costs the dynasty. Hidden regime `k` in {scarce, plentiful} x {safe, dangerous},
geometric dwell ~500 steps; logged in `info`, never observed. Held-out families per
ADR-E12: isomorphic variants and MU-variants.

**Child (four modules, ~1M params total, fixed).**
- *perception*: small CNN -> `f_t`. Trained only by downstream losses. No reconstruction.
- *body model*: MLP `(f_t, skin_t, e_t, d_t, a) -> (skin_{t+1}, e_{t+1}, d_{t+1})`; regression
  on the body's own next values. Gives the "gut feeling before an action" as a cheap query.
- *mode*: GRU(64) over `[f_t, e_t, d_t, a_{t-1}, body-model output]` -> `h_t`;
  `z_t = (1-a) z_{t-1} + a tanh(W h_t)`, dim 4, `a=0.1`; `z~ = z + N(0, sigma^2)`.
  Trained only by the actor's policy-gradient loss (z conditions the actor) and by the
  parent's REINFORCE loss backpropagated through `log pi_parent(knobs | z~)`. No other
  loss touches it.
- *actor/critic*: MLP `pi(a | f_t, e_t, d_t, z~_t)`, `V(...)`; PPO via existing
  `ppo_update`.
Milestone 2 adds *map* (successor features `psi(s)` by TD; value = `psi . w(z)` with
`w` produced by the mode module) and *deliberation* (n imagined steps over the map,
energy cost per step, depth chosen from `z~`).

**Parent.** `ParentLearned` unchanged; input dim 4+1; shaping knob inert.

**Analysis (offline).** C1–C5 as §5, per module lesions per ADR-E13, plus the E12
protocol: time-to-detect on MU-variants, transfer gap on isomorphic variants, and
whether `z` moves before the policy does.

**Sizes/budget.** B=256, T=128, PPO 4x4. Local smoke: 3 gens x 100 updates.
Vast.ai: 5 seeds x ablation grid.

**Milestones.** M1 world + four-module child + P1/P3/P4 + C1–C4 + isomorphic variants + novel-hazard
internalization test (capacity vs penalty grounding, ADR-E15).
M2 map + interventions (C5) + negative control (P1 off) + MU-variants. M3 deliberation
under P2 + internalization test (parent withdrawn in late generations). M4 MinAtar
regression S5 + parent representation-change action.
