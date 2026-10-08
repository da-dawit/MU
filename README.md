# IGEN emergent-affect line

> **Whose idea this is.** MU — robots that understand the world as people do, through their own body, felt memory,
> emotion, a parent across generations, and the stuck feeling that triggers a jump — is **Dawit Chun's idea**. Claude
> (Anthropic) implemented and tested it under his direction: the code, the benchmark, the experiments and these notes.

The next line of IGEN work. Not a patch on the curriculum scheduler in `igen_ppo/`;
a new child, a new world, the same parent-child dynasty.

**Aim in one paragraph.** Build an agent that develops emotion-like internal
states on its own because they help it act well in a world it can be hurt by,
and use those states to understand that world better. Keep IGEN's parent-child
cooperative dynasty. Replace the hand-computed affect signals with a learned,
low-bandwidth message from child to parent. Put the child in a world with
vulnerability, hidden regimes, and limited thinking time. Then test, against
criteria written down before any run, whether the message becomes slow,
valenced, and causally used, and whether removing the pressures makes it vanish.

    docs/ADR.md   decisions and why (E01..)
    docs/REFERENCES.md  bibliography + what is new against the closest work (the paradigm statement)
    docs/FDR.md   what the system must do, incl. pre-registered emergence criteria
    docs/OBS.md   decision log, verification log, results (only from real runs)
    docs/BENCHMARK.md  capability battery, baselines, scoring rules
    IDEA.md        the whole idea to the technical detail; defers to Step 1/configs/step1.yaml
    Step 1/        grid world milestone: README (go/no-go), math/ (proofs first), configs/

Keep these three current. They are the memory of the project.

## Co-regulation results (ADR-E42, OBS 5.30)

| infancy: the child cries, the caregiver hears it (never sees the body) and tends | food turns poisonous, all learning off: ours vs plain PPO (**see OBS 5.38: the recovery shown is mostly a transient**) |
|---|---|
| ![infancy](figures/e42/infancy_crying.gif) | ![poison](figures/e42/poison_side_by_side.gif) |

- `figures/e42/e42_1_deployed_alone.png`: every arm deployed alone. Blind care creates dependence.
- `figures/e42/e42_2_distress_and_weaning.png`: honest crying appears in infancy only if someone answers; weaning emerges. **Note (OBS 5.38):** pooled over generations; in the persisting-caregiver arm it is a generation-0 effect (the caregiver stopped answering infants afterwards).
- ~~`figures/e42/e42_3_poison_recovery.png`~~ **SUPERSEDED (OBS 5.38):** the within-life "recovery" is mostly a death/rebirth transient that also appears with no poison (sham).
- ~~`figures/e42/e42_4_z_lesion.png`~~ **SUPERSEDED (OBS 5.38):** the lesion effect shrinks to a small, noisy difference after sham correction; re-tested in the foundation batch (F4).

Regenerate: `python "Step 1/scripts/make_figures_e42.py"` and `python "Step 1/scripts/make_gifs_e42.py"`.

## Figures

![rollout](figures/rollout_env187.gif)

One trained child (per-env parent, seed 0, env 187) living through 240 steps: the grid on the
left, its learned affect `z` and body on the right, eating / hazard hits / deaths labelled.
Dead time (20 blank steps per death) is shown as the last view dimmed with a countdown and cut to 4 frames.
MP4: `figures/rollout_env187.mp4`. Render other agents with
`python "Step 1/scripts/make_videos.py" --env N` (needs the local traces file).

Regenerate with `python "Step 1/scripts/make_figures.py"` (reads `Step 1/results/`, writes `figures/`).
Sweeps ran on different world versions (docs/OBS.md), so compare levels only within one panel.
Checkpoints (`.pt`) and traces (`.npz`) are not in git; the affect-trace figure needs
`Step 1/results/q1_remote/decisive/per_env/emergent_seed0_traces.npz`.

| file | shows |
|---|---|
| fig1_levels_by_sweep | deployed child level per arm and seed, one panel per sweep |
| fig2_per_generation | best perf per generation across the dynasty |
| fig3_training_curves | eval perf vs env steps (validate + decisive sweeps) |
| fig4_affect_trace | z over a life history with drive, body-model error, events, latent regime, deaths |
| fig5_z_lesion | C5: hunger-dependent food approach with z intact / zeroed / shuffled |
| fig6_isomorphic_transfer | B3: survival after object relabel, action relabel, mirror |
| fig7_criteria | C1 slowness, C3 partial corr, B5 latent-regime belief |
| fig8_parent_knobs | per-env parent's knob choices over the dynasty |
