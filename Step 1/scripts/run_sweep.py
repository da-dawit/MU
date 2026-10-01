"""Step 1 sweep runner: arms x seeds -> results/<sweep>/<arm>_seed<k>.json (+ traces), then
criteria C1–C4 per run and an aggregate table. Resumable: existing result files are skipped.
Run: PYTHONPATH="Step 1" python "Step 1/scripts/run_sweep.py" --arms all_pressures no_vulnerability --seeds 0 1"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.config import default_config_path            # noqa: E402
from step1.training.dynasty import run_dynasty          # noqa: E402
from step1.training.family import run_family            # noqa: E402
from step1.analysis.criteria import run_all             # noqa: E402
from step1.analysis.probes import (c5_causal, b3_isomorphic, b4_novel_hazard,      # noqa: E402
                                   b6_mu_variants, b11_occlusion, adapt_probe, burned_once, und_probes)
from step1.config import WorldConfig                    # noqa: E402
from step1.world.batched import BatchedWorld            # noqa: E402
from step1.agent.child import ChildEmergent, ParentMind  # noqa: E402

SEARCHED = {"ent": [0.2158, 0.005], "lr": [1.4922, 0.6509], "gamma": [0.9561, 0.9657]}   # search round-3 winner

ARMS = {
    "all_pressures":    dict(method="emergent"),
    "no_vulnerability": dict(method="emergent", world=dict(vulnerability=False)),
    "no_regimes":       dict(method="emergent", world=dict(regimes_enabled=False)),
    "telemetry_parent": dict(method="telemetry"),
    "random_parent":    dict(method="random_parent"),
    "vanilla_ppo":      dict(method="vanilla"),
    "penalty_grounding": dict(method="emergent", world=dict(pain_grounding="penalty")),
    # ablations of the sweep-2 redesign (ADR-E19/E20/E21)
    "actor_sees_body":  dict(method="emergent", child=dict(actor=dict(sees_body=True))),
    "no_latent":        dict(method="emergent", world=dict(latent_regimes=False)),
    "single_rate_ema":  dict(method="emergent", child=dict(mode=dict(ema=[0.1, 0.1, 0.1, 0.1]))),
    "no_grounding":     dict(method="emergent", child=dict(grounding=dict(enabled=False))),
    # --- diagnostic: is there ANY headroom in the knob ranges the parent controls? (ADR-E25) ---
    "fixed_ent002":     dict(method="vanilla", parent=dict(fixed_knobs=[0.02, 1.0, 0.99])),
    "fixed_ent004":     dict(method="vanilla", parent=dict(fixed_knobs=[0.04, 1.0, 0.99])),
    "fixed_ent006":     dict(method="vanilla", parent=dict(fixed_knobs=[0.06, 1.0, 0.99])),
    "fixed_ent010":     dict(method="vanilla", parent=dict(fixed_knobs=[0.10, 1.0, 0.99])),
    "anneal_ent":       dict(method="vanilla", parent=dict(anneal_ent=[0.10, 0.02])),
    # the decisive control: a CONSTANT curriculum frozen at the learned parent's converged values.
    # If this matches the learned arm, the learned parent contributes nothing beyond a constant.
    "fixed_learned":    dict(method="vanilla", parent=dict(fixed_knobs=[0.059, 0.98, 0.970])),
    # --- ADR-E29: belief-revision rate. All arms share the SAME searched curriculum schedule; only how
    # eta_obj is set differs. Regime switches happen at random times, so no clock schedule can predict
    # them: this is the one lever where state-conditioning can win on merit. ---
    "eta_fix010":  dict(method="vanilla", parent=dict(schedule=SEARCHED, eta_obj=0.10)),
    "eta_fix030":  dict(method="vanilla", parent=dict(schedule=SEARCHED, eta_obj=0.30)),
    "eta_fix060":  dict(method="vanilla", parent=dict(schedule=SEARCHED, eta_obj=0.60)),
    "eta_sched":   dict(method="vanilla", parent=dict(schedule=dict(**SEARCHED, eta=[0.60, 0.10]))),
    "eta_learned": dict(method="emergent", parent=dict(schedule=SEARCHED, learn_eta_only=True, n_active=4,
                                                      update_mode="per_window", learn_from_gen0=True,
                                                      update_every=3, entropy_coef=1e-3, log_std_min=0.05)),
    # --- ADR-E31: PER-ENVIRONMENT curriculum. The parent reads each child's own z instead of the
    # average of 256 children in different hidden worlds, and gets B samples per window instead of 1.
    # A blind schedule emits one value for every env at time t, so it cannot express this. ---
    "per_env":          dict(method="emergent", parent=dict(per_env=True, update_mode="per_window",
                                                           learn_from_gen0=True, update_every=3,
                                                           entropy_coef=1e-3, log_std_min=0.05,
                                                           ent_ceil=0.30, init_knobs=[0.133, 0.70, 0.956])),
    # same, but starting from the searched blind schedule for the 3 curriculum knobs so the only new
    # thing is per-env deviation from a known-good baseline
    "per_env_sched":    dict(method="emergent", parent=dict(per_env=True, schedule=SEARCHED, learn_eta_only=True,
                                                           n_active=4, update_mode="per_window",
                                                           learn_from_gen0=True, update_every=3,
                                                           entropy_coef=1e-3, log_std_min=0.05)),
    # --- ADR-E34/E35 capability arms, both on top of per-env control ---
    "withdraw":         dict(method="emergent", parent=dict(per_env=True, update_mode="per_window",
                                                           learn_from_gen0=True, update_every=3,
                                                           entropy_coef=1e-3, log_std_min=0.05,
                                                           ent_ceil=0.30, init_knobs=[0.133, 0.70, 0.956],
                                                           withdraw_after_gen=2)),
    "deliberate":       dict(method="emergent", child=dict(plan_max=3, plan_cost=0.5),
                             parent=dict(per_env=True, update_mode="per_window", learn_from_gen0=True,
                                         update_every=3, entropy_coef=1e-3, log_std_min=0.05,
                                         ent_ceil=0.30, init_knobs=[0.133, 0.70, 0.956])),
    # --- improved learned parent: longer credit horizon, more decisions (ADR-E25) ---
    "learned_v2":       dict(method="emergent", parent=dict(window_discount=0.97, learn_from_gen0=True, update_every=3)),
    # ADR-E26: the parent gets a gradient step per WINDOW (~150/run) instead of per generation (2/run)
    "learned_v3":       dict(method="emergent", parent=dict(update_mode="per_window", learn_from_gen0=True,
                                                           update_every=3, entropy_coef=1e-3, log_std_min=0.05)),
    # ADR-E28: the learned parent freed from the 0.10 entropy ceiling and started at the searched
    # schedule's opening values. Tests whether reading the child's state beats the best blind schedule.
    "learned_v4":       dict(method="emergent", parent=dict(update_mode="per_window", learn_from_gen0=True,
                                                           update_every=3, entropy_coef=1e-3, log_std_min=0.05,
                                                           ent_ceil=0.30, init_knobs=[0.133, 0.70, 0.956])),
}

# --- ADR-E38 (math/06): the parent SHAPES each child's world. Every arm: the searched blind schedule
# for the curriculum knobs, per-env hidden meaning flips (the inverted rule set, q = 1/1500 per step),
# the child's belief-uncertainty channel on (math/05), lesson (3 updates) / test (3 updates) cadence
# with the parent scored on the last 2 TEST updates only (the first is a washout, gate V4). Only the source of the shaping differs.
_SH_WORLD = dict(shaping=True, inv_switch_prob=1.0 / 1500)
_SH_CHILD = dict(grounding=dict(uncertainty=True))
def _sh(mode, method="vanilla", child=None, **kw):
    par = dict(schedule=SEARCHED, update_every=6, shaping=dict(mode=mode, lesson=3, washout=1, **kw))
    if method == "emergent":
        par.update(update_mode="per_window", learn_from_gen0=True, entropy_coef=1e-3, log_std_min=0.05)
    return dict(method=method, world=dict(_SH_WORLD), child=child or dict(_SH_CHILD), parent=par)
# ADR-E44 core child (math/12): grounding + uncertainty v2, interoception only through a HIGH-FIDELITY affect
# channel (8 dims, two unfiltered, noise 0.05; OBS 5.36), and the co-regulation call head (math/10)
_CORE_MODE = dict(z_dim=8, ema=[1.0, 1.0, 0.3, 0.3, 0.1, 0.1, 0.03, 0.01], noise_std=0.05)
# uncertainty input OFF (OBS 5.37): it costs ~0.012 consistently and has shown no benefit anywhere
_CORE_CHILD = dict(grounding=dict(uncertainty=False), call=dict(enabled=True, cost=0.03), mode=dict(_CORE_MODE))
# ADR-E46 (math/14): the memory of the parallel emotion-memory child — Bayesian change-point beliefs, raw perception,
# and the emotion system telling memory how fast to doubt itself (em_link). Overrides per arm.
_PEM_G = lambda **kw: dict(dict(uncertainty=False, mem_rule="bayes", perceive="raw", em_link=True), **kw)
ARMS.update({
    "sh_none":        _sh("none"),                                          # control: blind schedule, no shaping
    # math/08 "basic learning": recurrent PPO in the same flipping world, no parent / beliefs / U, sees body.
    # Born fresh every generation with the schedule over its own life, exactly like the E41 children, so
    # the deployed plain agent has had the same one life of experience (not 4 generations of cloning).
    "plain_ppo":      dict(method="vanilla", world=dict(_SH_WORLD), dynasty=dict(warm_start=False),
                           child=dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=True)),
                           parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6,
                                       shaping=dict(mode="none", lesson=3, washout=1))),
    "sh_fixed_lo":    _sh("fixed", fixed=[0.03, 0.03, 0.2]),                # controls: the best a clock can do
    "sh_fixed_mid":   _sh("fixed", fixed=[0.10, 0.10, 0.5]),
    "sh_fixed_hi":    _sh("fixed", fixed=[0.20, 0.20, 0.8]),
    "sh_oracle_mid":  _sh("oracle", oracle_k=[0.10, 0.10, 0.5], oracle_H=1000),   # headroom bound (privileged)
    "sh_oracle_hi":   _sh("oracle", oracle_k=[0.20, 0.20, 0.8], oracle_H=1000),
    "sh_random":      _sh("random"),                                        # control: shaping without reading
    "sh_learned":     _sh("learned", method="emergent"),                    # THE SYSTEM
    "sh_learned_noU": _sh("learned", method="emergent", child=dict(grounding=dict(uncertainty=False))),
    # uncertainty v2 (math/05 §6, relative surprise): same comparisons on a child whose U is informative
    "sh_none_u2":     _sh("none", child=dict(grounding=dict(uncertainty=True, unc_mode="rel"))),
    "sh_random_u2":   _sh("random", child=dict(grounding=dict(uncertainty=True, unc_mode="rel"))),
    "sh_learned_u2":  _sh("learned", method="emergent", child=dict(grounding=dict(uncertainty=True, unc_mode="rel"))),
    # --- ADR-E39 (math/07): a parent with K = 4 children (own networks, 64 envs each), credited by each
    # child's LEARNING PROGRESS; best sibling seeds the next generation. Uncertainty v2 child. ---
    **{name: dict(method="family", world=dict(_SH_WORLD), child=dict(grounding=dict(uncertainty=True, unc_mode="rel")),
                  parent=dict(schedule=SEARCHED, update_every=6, family=dict(K=4, lesson=3, washout=1, **fam)))
       for name, fam in (("fam_none", dict(mode="none")),
                         ("fam_fixed_hi", dict(mode="fixed", fixed=[0.20, 0.20, 0.8])),
                         ("fam_fixed_max", dict(mode="fixed", fixed=[0.25, 0.25, 0.9])),
                         ("fam_sched_down", dict(mode="sched", **{"from": [0.25, 0.25, 0.9], "to": [0.0, 0.0, 0.0]})),
                         ("fam_sched_up", dict(mode="sched", **{"from": [0.0, 0.0, 0.0], "to": [0.25, 0.25, 0.9]})),
                         ("fam_random", dict(mode="random")),
                         ("fam_learned", dict(mode="learned", init=[0.10, 0.10, 0.5], parent_lr=3e-3)))},
    # --- ADR-E41 (math/09): born fresh, raised, grown up, becomes the parent. No child is ever cloned. ---
    **{name: dict(method="family", world=dict(_SH_WORLD),
                  child=dict(grounding=dict(uncertainty=True, unc_mode="rel"), **extra_child),
                  parent=dict(schedule=SEARCHED, update_every=6,
                              family=dict(K=4, lesson=3, washout=1, born_fresh=True, **fam)))
       for name, fam, extra_child in (
           ("life_none", dict(mode="none"), {}),
           ("life_fixed_hi", dict(mode="fixed", fixed=[0.20, 0.20, 0.8]), {}),
           ("life_wean", dict(mode="sched", **{"from": [0.25, 0.25, 0.9], "to": [0.0, 0.0, 0.0]}), {}),
           ("life_random", dict(mode="random"), {}),
           ("life_learned", dict(mode="learned", appraisal=True, init=[0.10, 0.10, 0.5], parent_lr=3e-3), {}),
           ("life_learned_noapp", dict(mode="learned", appraisal=False, init=[0.10, 0.10, 0.5], parent_lr=3e-3), {}),
           ("life_deliberate", dict(mode="learned", appraisal=True, init=[0.10, 0.10, 0.5], parent_lr=3e-3),
            dict(plan_max=3, plan_cost=0.5)))},
    # --- ADR-E42 (math/10): co-regulation. One child per family with ALL 256 envs (equal experience to plain
    # PPO), born fresh each generation; the caregiver hears the child's call and tends its body. ---
    **{name: dict(method="family", world=dict(_SH_WORLD),
                  child=dict(grounding=dict(uncertainty=True, unc_mode="rel"), call=dict(enabled=True, cost=0.03)),
                  parent=dict(schedule=SEARCHED, update_every=6,
                              family=dict(K=1, lesson=3, washout=1, born_fresh=True, mode="none", **fam)))
       for name, fam in (("care_learned", dict(care=dict(mode="learned", lam=[0.005, 0.3]))),
                         ("care_blind", dict(care=dict(mode="blind", p_blind=0.25, lam=[0.005, 0.3]))),
                         ("care_none", dict(care=dict(mode="none"))),
                         # control: is the parent's innate responsiveness needed to break the deadlock? (OBS 5.29)
                         ("care_noinnate", dict(care=dict(mode="learned", lam=[0.005, 0.3], innate=[0.27, 0.27]))))},
    # --- ADR-E43 (math/11): social referencing. The grown child of the previous generation watches each
    # child's scene with its OWN networks and shows its affect; the child receives it in its mode module. ---
    **{name: dict(method="family", world=dict(_SH_WORLD),
                  child=dict(grounding=dict(uncertainty=True, unc_mode="rel"), call=dict(enabled=True, cost=0.03),
                             social=dict(enabled=True)),
                  parent=dict(schedule=SEARCHED, update_every=6,
                              family=dict(K=1, lesson=3, washout=1, born_fresh=True, mode="none",
                                          care=dict(mode="learned", lam=[0.005, 0.3]), social=sref)))
       for name, sref in (("ref_parent", "parent"), ("ref_shuffled", "shuffled"))},
    # --- ADR-E43 revised (OBS 5.32): stable meanings + a NOVEL hazard type the parent has met in its life;
    # the parent's expression is its somatic marker (gut). The visual-cliff setup. ---
    **{name: dict(method="family", world=dict(shaping=True, inv_switch_prob=0.0, n_novel=1),
                  child=dict(grounding=dict(uncertainty=True, unc_mode="rel"), call=dict(enabled=True, cost=0.03),
                             **({"social": dict(enabled=True, expr="sides")} if sref else {})),
                  parent=dict(schedule=SEARCHED, update_every=6,
                              family=dict(K=1, lesson=3, washout=1, born_fresh=True, mode="none",
                                          care=dict(mode="learned", lam=[0.005, 0.3]), **({"social": sref} if sref else {}))))
       for name, sref in (("cliff_parent", "parent"), ("cliff_shuffled", "shuffled"), ("cliff_care", None))},
    # control: the caregiver starts over every generation (does caregiving continuity carry the generational gain?)
    "cliff_care_reset": dict(method="family", world=dict(shaping=True, inv_switch_prob=0.0, n_novel=1),
                             child=dict(grounding=dict(uncertainty=True, unc_mode="rel"), call=dict(enabled=True, cost=0.03)),
                             parent=dict(schedule=SEARCHED, update_every=6,
                                         family=dict(K=1, lesson=3, washout=1, born_fresh=True, mode="none",
                                                     care=dict(mode="learned", lam=[0.005, 0.3], reset_each_gen=True)))),
    "cliff_plain": dict(method="vanilla", world=dict(shaping=True, inv_switch_prob=0.0, n_novel=1), dynasty=dict(warm_start=False),
                        child=dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=True)),
                        parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6,
                                    shaping=dict(mode="none", lesson=3, washout=1))),
    # --- OBS 5.36 ablation: why is plain PPO far better in the STABLE world? One component at a time,
    # single fresh life, visual-cliff world, no parent, no caregiver. ---
    **{name: dict(method="vanilla", world=dict(shaping=True, inv_switch_prob=0.0, n_novel=1), dynasty=dict(warm_start=False),
                  child=dict(grounding=dict(enabled=g, uncertainty=u, unc_mode="rel"), actor=dict(sees_body=sb)),
                  parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6, shaping=dict(mode="none", lesson=3, washout=1)))
       for name, g, u, sb in (("abl_plain", False, False, True),        # = cliff_plain
                              ("abl_ground", True, False, True),        # + body-grounded perception (ADR-E23)
                              ("abl_zroute", False, False, False),      # + interoception only through z (ADR-E19)
                              ("abl_ours", True, True, False))},        # our child (grounding + U + z-route), no care
    # OBS 5.36: the z-route costs ~0.06. Same routes, a higher-FIDELITY affect channel: 8 dims (two unfiltered),
    # half the noise. Keeps interoception reaching action only through z (the thesis mechanism).
    **{name: dict(method="vanilla", world=dict(shaping=True, inv_switch_prob=0.0, n_novel=1), dynasty=dict(warm_start=False),
                  child=dict(grounding=dict(enabled=g, uncertainty=u, unc_mode="rel"), actor=dict(sees_body=False),
                             mode=dict(z_dim=8, ema=[1.0, 1.0, 0.3, 0.3, 0.1, 0.1, 0.03, 0.01], noise_std=0.05)),
                  parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6, shaping=dict(mode="none", lesson=3, washout=1)))
       for name, g, u in (("abl_zroute_wide", False, False), ("abl_ours_wide", True, True),
                          ("abl_ground_wide", True, False))},          # grounding + high-fidelity z-route, no uncertainty input
    # ================= ADR-E44 THE FOUNDATION (math/12): one frozen core configuration =================
    **{f"{name}_{wname}": spec for wname, wdict in (("stable", dict(shaping=True, inv_switch_prob=0.0, n_novel=1)),
                                                    ("flip", dict(shaping=True, inv_switch_prob=1.0 / 1500)))
       for name, spec in (
           ("core", dict(method="family", world=dict(wdict), child=dict(_CORE_CHILD),
                         parent=dict(schedule=SEARCHED, update_every=6, family=dict(K=1, lesson=3, washout=1, born_fresh=True,
                                     mode="none", care=dict(mode="learned", lam=[0.005, 0.3], policy="binned", lr=0.05))))),
           ("core_alone", dict(method="family", world=dict(wdict), child=dict(_CORE_CHILD),
                               parent=dict(schedule=SEARCHED, update_every=6, family=dict(K=1, lesson=3, washout=1, born_fresh=True,
                                           mode="none", care=dict(mode="none"))))),
           ("core_reset", dict(method="family", world=dict(wdict), child=dict(_CORE_CHILD),
                               parent=dict(schedule=SEARCHED, update_every=6, family=dict(K=1, lesson=3, washout=1, born_fresh=True,
                                           mode="none", care=dict(mode="learned", lam=[0.005, 0.3], reset_each_gen=True, policy="binned", lr=0.05))))),
           # ONE life, deployed as is: plain used to deploy the best of 4 independent lives while core deploys its
           # last life only - a selection advantage about the size of F1's margin (pre-box review, OBS 5.39)
           ("plain", dict(method="vanilla", world=dict(wdict), dynasty=dict(warm_start=False, generations=1),
                          child=dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=True), mode=dict(_CORE_MODE)),
                          parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6,
                                      shaping=dict(mode="none", lesson=3, washout=1)))))},
    # ================= ADR-E45 DIAGNOSTIC (math/13): why does our child lose to plain PPO at scale, and does a
    # developed gut feeling fix it? One life each, 256 envs, stable world WITHOUT the novel hazard in training. Every arm
    # with belief tables uses the bias-corrected one-contact memory (first_full, math/13 §2b) except ground_ema, which isolates that change. ======
    **{f"diag_{name}": dict(method="vanilla", world=dict(shaping=True, inv_switch_prob=0.0), dynasty=dict(warm_start=False, generations=1),
                            child=dict(mode=dict(_CORE_MODE), **ch),
                            parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6, shaping=dict(mode="none", lesson=3, washout=1)))
       for name, ch in (
           ("plain", dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=True))),
           # CONTROL: plain PPO handed the same fast gut directly (tables learn; perception and actions stay plain)
           ("plain_gut", dict(grounding=dict(enabled=True, uncertainty=False, first_full=True, perceive="raw", map_actions=False),
                              actor=dict(sees_body=True), gut=dict(fast="body_slots"))),
           ("ours", dict(grounding=dict(uncertainty=False, first_full=True), actor=dict(sees_body=False), call=dict(enabled=True, cost=0.03))),
           ("ours_nocry", dict(grounding=dict(uncertainty=False, first_full=True), actor=dict(sees_body=False))),
           ("ours_gut", dict(grounding=dict(uncertainty=False, first_full=True), actor=dict(sees_body=False), gut=dict(fast="mode"))),
           ("ours_gut_both", dict(grounding=dict(uncertainty=False, first_full=True, perceive="both"), actor=dict(sees_body=False), gut=dict(fast="mode"))),
           ("zroute", dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=False))),
           ("ground", dict(grounding=dict(uncertainty=False, first_full=True), actor=dict(sees_body=True))),
           # the one arm with the OLD memory (30 % of a contact remembered, math/13 §2b): isolates first_full itself
           ("ground_ema", dict(grounding=dict(uncertainty=False, first_full=False), actor=dict(sees_body=True))))},
    # ================= ADR-E46 THE PARALLEL EMOTION-MEMORY CHILD (math/14) =================
    # One life each, stable world (novel hazard held out) and flip world (hidden meaning flips, 1/1500 per step).
    # parallel: memory -> actor directly (per-move gut) AND -> emotion; interoception only through z; emotion -> memory.
    # Controls: plain PPO; plain + the same memory handed straight to the actor (body seen directly, no emotion route);
    # the serial child (grounded perception, memory reaches action only through emotion); the link off (fixed q).
    **{f"pem_{name}_{wname}": dict(method="vanilla", world=dict(wdict), dynasty=dict(warm_start=False, generations=1),
                                   child=dict(mode=dict(_CORE_MODE), **ch),
                                   parent=dict(schedule=SEARCHED, schedule_over="life", update_every=6,
                                               shaping=dict(mode="none", lesson=3, washout=1)))
       for wname, wdict in (("stable", dict(shaping=True, inv_switch_prob=0.0)),
                            ("flip", dict(shaping=True, inv_switch_prob=1.0 / 1500)))
       for name, ch in (
           ("plain", dict(grounding=dict(enabled=False, uncertainty=False), actor=dict(sees_body=True))),
           ("plaingut", dict(grounding=_PEM_G(em_link=False, map_actions=False), actor=dict(sees_body=True), gut=dict(fast="body_slots"))),
           ("parallel", dict(grounding=_PEM_G(), actor=dict(sees_body=False), gut=dict(fast="body_slots"))),
           ("parallel_fixedq", dict(grounding=_PEM_G(em_link=False), actor=dict(sees_body=False), gut=dict(fast="body_slots"))),
           ("serial", dict(grounding=_PEM_G(perceive="consequence"), actor=dict(sees_body=False), gut=dict(fast="mode"))),
           # math/15 U1: the parallel child that also SEES through its memory (raw planes + what each thing does to the
           # body, as maps): does body-grounded perception (pillar 2) make transfer to a recoloured world work?
           ("parallel_both", dict(grounding=_PEM_G(perceive="both"), actor=dict(sees_body=False), gut=dict(fast="body_slots"))))},
    # follow-up if G1 passes but the learned parent under-captures: more decisions per run. Lesson 2,
    # washout 1, scored test 1 -> window 4 (37 per generation instead of 25), higher parent lr.
    "sh_learned_fast": dict(_sh("learned", method="emergent"), parent=dict(
        schedule=SEARCHED, update_every=4, shaping=dict(mode="learned", lesson=2, washout=1),
        update_mode="per_window", learn_from_gen0=True, entropy_coef=1e-3, log_std_min=0.05, lr=1e-2)),
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_config_path()))
    ap.add_argument("--arms", nargs="+", default=["all_pressures", "no_vulnerability", "vanilla_ppo"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/sweep1")
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--gens", type=int, default=None)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--trace-rollouts", type=int, default=4)   # 4 x 128 x B steps of held-out traces
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--world-device", default="cpu", help="the world stays on CPU: on GPU its per-step syncs make it 10x slower")
    ap.add_argument("--arm-json", default=None, help="ad-hoc arm spec as JSON (quoting is fragile under xargs; prefer --arm-json-file)")
    ap.add_argument("--arm-json-file", default=None, help="path to a JSON file holding an ad-hoc arm spec")
    ap.add_argument("--arm-name", default="_json", help="directory name for the ad-hoc arm")
    ap.add_argument("--probes", action="store_true", help="run C5 / B3 / B4 on each deployed child")
    ap.add_argument("--novel-updates", type=int, default=15)
    ap.add_argument("--probe-set", default="all", choices=["all", "core", "diag", "pem", "und"],
                    help="core = only the adaptation probe with poison/sham twins (all that report_core uses)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = yaml.safe_load(open(args.config)); crit = raw["criteria"]
    if args.arm_json or args.arm_json_file:
        spec_txt = args.arm_json or Path(args.arm_json_file).read_text()
        if not spec_txt.strip():
            sys.exit(f"--arm-json-file {args.arm_json_file} is empty; refusing to fall back to the default arms")
        try:
            ARMS[args.arm_name] = json.loads(spec_txt)
        except json.JSONDecodeError as e:
            sys.exit(f"--arm-json{'-file' if args.arm_json_file else ''} is not valid JSON: {e}")
        args.arms = [args.arm_name]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    table = {}
    for arm in args.arms:
        spec = ARMS[arm]
        for seed in args.seeds:
            tag = f"{arm}_seed{seed}"
            jf = out / f"{spec['method']}_seed{seed}.json"
            arm_dir = out / arm
            jf = arm_dir / f"{spec['method']}_seed{seed}.json"
            if jf.exists():
                print(f"[skip] {tag}"); res = json.load(open(jf))
            else:
                ov = dict(world=spec.get("world", {}), child=spec.get("child", {}),
                          parent=spec.get("parent", {}), dynasty=spec.get("dynasty", {}), world_device=args.world_device)   # parent was missing: sweep 4 was void
                if args.envs: ov["num_envs"] = args.envs
                if args.gens: ov["generations"] = args.gens
                if args.updates: ov["updates_per_gen"] = args.updates
                t0 = time.time(); print(f"[run] {tag} ...", flush=True)
                runner = run_family if spec["method"] == "family" else (lambda *a, **k: run_dynasty(a[0], spec["method"], *a[1:], **k))
                res = runner(args.config, seed, overrides=ov, out_dir=str(arm_dir),
                             trace_rollouts=args.trace_rollouts, log=lambda m: None, device=args.device,
                             wandb_group=arm, wandb_name=f"{arm}_seed{seed}", wandb_tags=[arm, f"seed{seed}", "sweep"])
                print(f"[done] {tag} best={res['best_perf']:+.4f} deployed={res['deployed']} {time.time() - t0:.0f}s", flush=True)
            tf = arm_dir / f"{spec['method']}_seed{seed}_traces.npz"
            crit_res = None
            if tf.exists():
                tr = dict(np.load(tf))
                crit_res = run_all(tr, crit)
                if args.probes:
                    pf = arm_dir / f"{spec['method']}_seed{seed}_probes.json"
                    if pf.exists():
                        crit_res["probes"] = json.load(open(pf))
                    else:
                        ck = torch.load(arm_dir / f"{spec['method']}_seed{seed}.pt", weights_only=False)
                        wcfg = WorldConfig.from_yaml(args.config, spec.get("world", {}))
                        B = args.envs or raw["world"]["num_envs"]; T = raw["world"]["rollout_len"]
                        ew = BatchedWorld(wcfg, B, seed=seed + 100_000, device=args.world_device)
                        acfg_run = raw["child"]
                        for k, v in spec.get("child", {}).items():
                            acfg_run = dict(acfg_run); acfg_run[k] = {**acfg_run.get(k, {}), **v} if isinstance(v, dict) else v
                        child = ChildEmergent(acfg_run, ew, seed=seed + 5, rollout_len=T, device=args.device)
                        child.load(ck["child"]); child.attach(ew.reset(seed + 5))
                        if args.probe_set == "diag":        # math/13 diagnostic: only the burned-once probe
                            probes = dict(BURN=burned_once(child, wcfg, B, seed=seed))
                        elif args.probe_set == "und":       # math/15: pem's dissociation + the understanding battery
                            probes = dict(BURN=burned_once(child, wcfg, B, seed=seed), **und_probes(child, wcfg, B, seed=seed))
                        elif args.probe_set == "pem":       # math/14: dissociation in every arm; adaptation in the flip world
                            probes = dict(BURN=burned_once(child, wcfg, B, seed=seed))
                            if float(spec.get("world", {}).get("inv_switch_prob", 0.0)) > 0:
                                probes["ADAPT"] = adapt_probe(child, wcfg, B, seed=seed, conds=[
                                    "live", "live_emoff", "live_zlesion", "frozen", "sham_live", "poison_live", "poison_live_emoff"])
                        elif args.probe_set == "core":      # only what report_core uses (review, compute lens)
                            probes = dict(ADAPT=adapt_probe(child, wcfg, B, seed=seed, conds=[
                                "poison_live", "poison_frozen", "poison_live_zlesion", "sham_live", "sham_frozen", "sham_live_zlesion"]))
                        else:
                          probes = dict(C5=c5_causal(child, ew, tr, crit, seed=seed),
                                      B3=b3_isomorphic(child, wcfg, B, seed=seed),
                                      B6=b6_mu_variants(child, wcfg, B, seed=seed),
                                      B11=b11_occlusion(child, wcfg, B, seed=seed),
                                      ADAPT=adapt_probe(child, wcfg, B, seed=seed, watcher_factory=(
                                          (lambda w, shuffle=False, _s=ck.get("grown_parent"), _a=acfg_run:
                                           ParentMind(_a, w, _s, device=args.device, shuffle=shuffle, seed=seed))
                                          if child.social and ck.get("grown_parent") is not None else None)),
                                      B4=b4_novel_hazard(ck["child"], acfg_run, wcfg, B, T, K=args.novel_updates, seed=seed, device=args.device))
                        json.dump(probes, open(pf, "w"), indent=1, default=float)
                        crit_res["probes"] = probes
                json.dump(crit_res, open(arm_dir / f"{spec['method']}_seed{seed}_criteria.json", "w"), indent=1, default=float)
            wb = res.pop("_wb", None)
            if wb is not None:
                wb.log_final(res["config"]["G"] * res["config"]["U"] + 1, res["deployed"], crit_res, (crit_res or {}).get("probes"))
                # the run's result files go to W&B as soon as it finishes, so a lost box loses nothing (OBS 5.23)
                try:
                    if wb.run is not None:
                        import wandb
                        art = wandb.Artifact(f"{arm}_seed{seed}", type="run-results")
                        for f in list(arm_dir.glob(f"{spec['method']}_seed{seed}*.json")) + list(arm_dir.glob(f"{spec['method']}_seed{seed}.pt")):
                            art.add_file(str(f))                # the checkpoint too (~1 MB): P4 and re-probing need it
                        wb.run.log_artifact(art)
                except Exception as e:                  # never let logging kill a finished run
                    print(f"[wandb] artifact upload failed ({e})")
                wb.finish()
            table.setdefault(arm, []).append(dict(seed=seed, best=res["best_perf"], deployed=res["deployed"], criteria=crit_res))
    # aggregate
    agg = {}
    for arm, rows in table.items():
        lv = [r["deployed"]["level"] for r in rows]; ml = [r["deployed"]["mean_life"] for r in rows]
        a = dict(n=len(rows), level_mean=float(np.mean(lv)), level_std=float(np.std(lv)),
                 life_mean=float(np.mean(ml)), life_std=float(np.std(ml)))
        for c in ("C1", "C2", "C3", "C4"):
            a[f"{c}_pass"] = sum(int(bool(r["criteria"] and r["criteria"][c]["passed"])) for r in rows)
        pr = [r["criteria"]["probes"] for r in rows if r["criteria"] and "probes" in r["criteria"]
              and all(k in r["criteria"]["probes"] for k in ("C5", "B3", "B4"))]      # lean probe sets skip the summary
        if pr:
            a["C5_pass"] = sum(int(p["C5"]["passed"]) for p in pr)
            a["C5_lesion_drop"] = float(np.mean([p["C5"]["lesion_survival_drop"] for p in pr]))
            a["B3_life_ratio"] = {k: float(np.mean([p["B3"][k]["life_ratio"] for p in pr])) for k in ("plane_perm", "action_perm", "mirror")}
            a["B4_novel_drop"] = float(np.mean([p["B4"]["novel_drop_ratio"] for p in pr]))
        agg[arm] = a
        print(f"{arm:18s} n={a['n']} level={a['level_mean']:+.4f}±{a['level_std']:.4f} life={a['life_mean']:6.1f}±{a['life_std']:.1f} "
              f"C1={a['C1_pass']} C2={a['C2_pass']} C3={a['C3_pass']} C4={a['C4_pass']}" + (f" C5={a['C5_pass']} lesion={a['C5_lesion_drop']:+.2f} B3={ {k: round(v, 2) for k, v in a['B3_life_ratio'].items()} } B4drop={a['B4_novel_drop']:+.2f}" if pr else ""))
    json.dump(dict(table=table, aggregate=agg), open(out / "aggregate.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
