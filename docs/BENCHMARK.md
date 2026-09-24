# Benchmarking method — IGEN emergent-affect line

Draft 2026-09-21. Companion to FDR §5–§8. The claim is understanding, not score, so
the benchmark is a **capability battery** under **fixed compute and fixed parameters**,
scored mostly on **held-out world families**, against baselines that would embarrass
us if they won.

## Rules

1. Equal env steps and equal parameter count for every method. Scaling is not a move.
2. Training distribution return is a sanity check only. Headline numbers come from
   held-out families the agent never trained on.
3. One lockbox family per probe, generated from a seed nobody looks at until the final
   sweep, so the method cannot be tuned to the benchmark.
4. Pre-registered thresholds (OBS §3) before the first sweep. n >= 5 seeds; n = 10 for
   any contested difference. Overlapping std = tie, reported as a tie.
5. Every number from a real run, with config, commit, hardware.

## Baselines (all with the same body and world)

| baseline | what it tests |
|---|---|
| vanilla PPO, same body | is any of the machinery needed |
| PPO + hand-computed 8 affect signals (old IGEN parent) | learned z vs telemetry |
| PPO + random parent | any control vs learned control (old lesson) |
| penalty-grounded pain (`pain_grounding: penalty`) | capacity grounding vs reward label |
| monolithic GRU, same parameter count | modularity vs one network |
| 2x and 4x parameter monolith | structure vs scale (we must beat the 2x; report the 4x) |
| no-parent, no-dynasty | inheritance vs single life |

## Probe battery

| id | probe | measures | metric |
|---|---|---|---|
| B1 | in-distribution survival/return | sanity | return, survival time |
| B2 | hidden regime switch | tracking the world's trend | time-to-recover, return dip |
| B3 | isomorphic variants (recolor, permute actions, mirror) | mapping onto the body | zero-shot return, episodes-to-recover |
| B4 | novel hazard type | grounded pain, internalization | contacts before avoidance; avoidance transfer |
| B5 | MU-variants (rules changed so old strategy provably fails) | detect impossibility, change level | time-to-detect, time-to-solve, z shift before behavior |
| B6 | emergence criteria C1–C5 on z | is there an emotion-like state | pass/fail per criterion, effect sizes |
| B7 | lesion battery, one module at a time | does each module earn its place | which capability dies (B1–B5 deltas) |
| B8 | efficiency | no wasted compute | steps-to-threshold, capability per parameter per sample |
| B9 | internalization | child takes over the parent | parent withdrawn in late gens: return held; z predicts parent's knobs |
| B10 | MinAtar regression | continuity with `igen_ppo` | deployed return vs old `igen_learned` |
| B11 | occluded senses (remove a skin side / warmth / energy readout) | deciding with missing input via the body model | survival and return vs full senses; body-model lesion must make it worse |

## Scoring

- Report a **capability profile** (one row per probe), not a single number.
- Headline aggregate: **mean normalized rank across probes B2–B5, B8, B9**, as in
  `igen_ppo/docs/METRICS.md`. B1 and B10 are gates, B6 and B7 are property checks.
- Normalize each probe between the random policy and the best method on that probe.

## External validation (milestone 4, optional)

Crafter (survival with food, health, energy, and a 22-achievement battery, designed for
1M-step sample-efficiency comparisons) is the closest reviewer-recognized benchmark to
this world. Use it as an external check of B1/B2/B8, not as the primary benchmark.
MiniHack/ProcGen measure return and generalization but have no body.

## What "winning" means

Highest aggregate rank with non-overlapping error bars against vanilla PPO, the
telemetry parent, and the same-size monolith; beats the 2x monolith; B6 passes only
when the pressures are on and fails under the no-vulnerability control; every retained
module kills a named capability when lesioned. A tie with the monolith on B1 is fine.
A tie everywhere means the structure is not earning its cost, and we say so.
