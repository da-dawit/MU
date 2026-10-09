"""MU-Bench v0 protocol (math/16 §4–5). A life: a development stream of objects from the known families, then three test
streams with nothing reset — new instances of known families, look-alike jars with opposite needs (M7), and families never
met (analogy by essence). Up to K attempts per object; an object ends when held (success), broken, or out of attempts.

  python scripts/run_mubench.py --agents mu2 visual oracle fixed10 --seeds 0 1 2 3 --dev 60 --test 30 --out results/mubench

Agents: mu2 (v1) and its ablations mu2_nofear / mu2_noessence / mu2_noprobe, mu2_v0 (the frozen v0), visual (MU-2 v1 with
looks only: no feel, no heft), ladder (gentle first, double after a slip), oracle, fixedN, and the trained baselines pg / rl2
(trained on --train objects; `rl2@60` trains on 60, for matched experience).
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.mubench.env import MUBenchEnv, FAMILIES, NOVEL, sample_object          # noqa: E402
from step1.mubench.env import FAMILIES_V2, NOVEL_V2, LOOKALIKE_V2                 # noqa: E402
from step1.mubench.tasks import get_task, TASK_NAMES                              # noqa: E402
from step1.mubench.mu2 import MU2, Oracle, Fixed, Ladder, PROBE                   # noqa: E402
from step1.mubench.mu2_v0 import MU2v0                                            # noqa: E402
from step1.mubench.mu2_v2 import MU2v2, MU2v21, MU2v22, MU2v23, MU2v24, MU2v25, MU2E, MU2EB, MU2EP   # noqa: E402
from step1.mubench.mu2_v2 import MU2EG, GrownParent, OracleParent                                   # noqa: E402
from step1.mubench.baselines import PGBandit, RL2, VariBAD, PPO, TD3, MFEC       # noqa: E402
from step1.training.wandb_logger import WandbLogger                               # noqa: E402


ENV_CLS = MUBenchEnv            # the task's environment (set by --task; the MU-Bench suite, OBS 5.65)

# v1-family agents re-pool every record for every decision (quadratic in experience): no 3,000-object online stream
ONLINE_SKIP = {"mu2", "mu2_v0", "mu2_fear75", "mu2_nofear", "mu2_noessence", "mu2_noprobe", "visual"}


def make(name, env, seed):
    base = name.split("@")[0]
    if base == "mu2":
        return MU2(seed=seed)
    if base == "mu2_v0":
        return MU2v0(seed=seed)
    if base == "mu2v2":                                         # v2: concepts (kinds) — OBS 5.51
        return MU2v2(seed=seed)
    if base == "mu2v2_nofear":
        return MU2v2(fear=None, seed=seed)
    if base == "mu2v2_noessence":
        return MU2v2(essence=0.0, seed=seed)
    if base == "mu2v2_noprobe":
        return MU2v2(probe=False, seed=seed)
    if base == "visual2":                                       # v2 with looks only: no feel, no heft
        return MU2v2(felt=False, probe=False, seed=seed)
    if base == "mu2v21":                                        # v2.1: fear also covers the kinds' base rates (OBS 5.52)
        return MU2v21(seed=seed)
    if base == "mu2v21_noprobe":
        return MU2v21(probe=False, seed=seed)
    if base == "visual21":
        return MU2v21(felt=False, probe=False, seed=seed)
    if base == "mu2v22":                                        # v2.2: feel-first judged over individual past objects
        return MU2v22(seed=seed)
    if base == "mu2v22_noprobe":
        return MU2v22(probe=False, seed=seed)
    if base == "visual22":
        return MU2v22(felt=False, probe=False, seed=seed)
    if base == "mu2v23":                                        # v2.3: the grip, too, from "which past object is this like?"
        return MU2v23(seed=seed)
    if base == "mu2v23_noprobe":
        return MU2v23(probe=False, seed=seed)
    if base == "visual23":
        return MU2v23(felt=False, probe=False, seed=seed)
    if base == "mu2v24":                                        # v2.4: the population break prior has fixed strength
        return MU2v24(seed=seed)
    if base == "mu2v24_noprobe":
        return MU2v24(probe=False, seed=seed)
    if base == "visual24":
        return MU2v24(felt=False, probe=False, seed=seed)
    # ablations of the "mind" (OBS 5.58): each removes one part, so the paper can show what each part buys
    if base == "mu2v24_nofear":                                 # no fear of the irreversible (posterior draws for breaking too)
        return MU2v24(fear=None, seed=seed)
    if base == "mu2v24_noessence":                              # no analogy by feel across looks
        return MU2v24(essence=0.0, seed=seed)
    # "concepts only, no past cases" is MU-2 v2 itself ("mu2v2"): v2.2-v2.4 added exactly the case-based parts
    if base == "mu2e":                                          # MU-2 with emotion (E1-E4, OBS 5.60)
        return MU2E(seed=seed)
    if base == "mu2ep":                                         # + a parent who answers honest calls (IDEA.md pillar 1)
        return MU2EP(seed=seed)
    if base == "mu2ep_wean":                                    # the parent is there in childhood (development), then leaves
        return MU2EP(seed=seed)
    if base in ("mu2w_told", "mu2w_untold", "mu2w_ungrounded"):  # the words test (OBS 5.72): the latest mind + a parent
        return MU2EG(seed=seed, parent=True, e1v2=True, blame_looks=True, feel_law=True, touch=True)
    if base in ("sb3ppo", "sb3td3", "sb3sac", "sb3dqn", "sb3a2c", "sb3rppo"):   # Stable-Baselines3 (OBS 5.69, 5.75): run by sb3_agents
        return None
    if base == "mu2e2":                                         # emotion with E1 v2 (expected vs unexpected uncertainty, OBS 5.65)
        return MU2EB(seed=seed, e1v2=True)
    if base == "mu2e3":                                         # + the feel law per past case (OBS 5.67)
        return MU2EB(seed=seed, e1v2=True, feel_law=True)
    if base == "mu2e4":                                         # + blame by looks (OBS 5.67)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True)
    if base == "mu2e5":                                         # + blame by looks + the feel law (OBS 5.67)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True)
    if base in ("mu2e5_noemo", "mu2e5_noE2", "mu2e5_noE3", "mu2e5_noE4", "mu2e5_onlyE1"):
        # CLEAN LESIONS of the final mind (OBS 5.77): only emotion is removed; the feel law, pain, self-prediction and
        # everything else stay. (mu2e_noemotion is v1-based and also lacks the feel law, which is memory, not emotion.)
        kw = dict(seed=seed, e1v2=True, blame_looks=True, feel_law=True)
        kw.update({"mu2e5_noemo": dict(e1v2=False, link=False, mood_fear=False, jump=False, q0=0.0, fear=0.75),
                   "mu2e5_noE2": dict(link=False), "mu2e5_noE3": dict(mood_fear=False, fear=0.75),
                   "mu2e5_noE4": dict(jump=False),
                   "mu2e5_onlyE1": dict(link=False, mood_fear=False, fear=0.75, jump=False)}[base])
        return MU2EB(**kw)
    if base == "mu2e6":                                         # + touch: the probe's felt resistance (OBS 5.71)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True)
    if base == "mu2e7":                                         # + a law across kinds (reasoning by structure, OBS 5.74)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True)
    if base == "mu2e8":                                         # + a plan that knows it cannot stop early (OBS 5.74)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, forced=True)
    if base == "mu2e9":                                         # + both: the law and the plan without a free stop
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True)
    if base in ("mu2e11", "mu2e12"):                            # + doubt the looks when the feel disagrees (OBS 5.78)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True,
                     remap=True, feel_load=True, feel_sigma="law", feel_bounds=True, anxiety=base == "mu2e12")
    if base == "mu2e13":                                        # + MU learns its own arm's pull (OBS 5.80)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True,
                     remap=True, feel_load=True, feel_sigma="law", feel_bounds=True, body_schema=True)
    if base == "mu2e14":                                        # + the MU jump v2: re-map when stuck (OBS 5.80)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True,
                     remap=True, feel_load=True, feel_sigma="law", feel_bounds=True, body_schema=True, jump_remap=True)
    if base == "mu2e15":                                        # mu2e13 + E2 v3 anxiety -> checking (OBS 5.80)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True,
                     remap=True, feel_load=True, feel_sigma="law", feel_bounds=True, body_schema=True, anxiety=True)
    if base == "mu2e10":                                        # + E2 v3: anxiety -> checking (OBS 5.77)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True, anxiety=True)
    if base == "mu2e16":                                        # mu2e15 + E5: worlds come back (OBS 5.83)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, touch=True, law=True, forced=True,
                     remap=True, feel_load=True, feel_sigma="law", feel_bounds=True, body_schema=True, anxiety=True, reserve=True)
    if base == "mu2e15_noemo":                                  # the CLEAN emotion lesion of the best mind (OBS 5.82): no
        return MU2EB(seed=seed, e1v2=False, link=False, mood_fear=False, jump=False, q0=0.0, fear=0.75,   # E1-E4, no anxiety,
                     blame_looks=True, feel_law=True, touch=True, law=True, forced=True, remap=True,       # no vigilance; touch,
                     feel_load=True, feel_sigma="law", feel_bounds=True, body_schema=True)                 # feel and law kept
    if base == "mu2e15_visual":                                 # the best mind with looks only: no feel, no probe (S7)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, felt=False, probe=False, law=True, forced=True,
                     anxiety=True)
    if base == "mu2e5_visual":                                  # the same mind with looks only (S7)
        return MU2EB(seed=seed, e1v2=True, blame_looks=True, feel_law=True, felt=False, probe=False)
    if base in ("mu2eg5", "mu2eg5_alone", "mu2eg5_oracle", "mu2eg5_calls"):   # the dynasty with the final emotion
        return MU2EG(seed=seed, parent=base != "mu2eg5_alone", e1v2=True, blame_looks=True, feel_law=True)
    if base == "mu2e2_visual":                                  # the same mind with looks only: no feel, no probe (S7)
        return MU2EB(seed=seed, e1v2=True, felt=False, probe=False)
    if base in ("mu2eg2", "mu2eg2_alone", "mu2eg2_oracle", "mu2eg2_calls"):   # the dynasty with E1 v2
        return MU2EG(seed=seed, parent=base != "mu2eg2_alone", e1v2=True)
    if base in ("mu2eg", "mu2eg_calls", "mu2eg_oracle", "mu2eg_alone", "mu2eg_nowords", "mu2eg_notrust", "mu2eg_cw", "mu2eg_cw_alone"):
        # pillar 1 across generations (OBS 5.63): raised by the last generation's grown MU (calls + it watches and steps in),
        # calls only, an oracle parent, alone; nowords = a warning only redirects the act (it does not tell the child that
        # things break there); notrust = the innate trust never changes
        # cw = the warning's word is also kept with the warned object's memory (OBS 5.64); cw_alone = the same child, no parent
        return MU2EG(seed=seed, parent=base not in ("mu2eg_alone", "mu2eg_cw_alone"), words=base != "mu2eg_nowords",
                     case_words=base in ("mu2eg_cw", "mu2eg_cw_alone"), trust=(3e6, 1e6) if base == "mu2eg_notrust" else (3.0, 1.0))
    if base == "mu2eb":                                         # + the body's pain, + self-prediction (OBS 5.61)
        return MU2EB(seed=seed)
    if base == "mu2eb_nopain":                                  # the same agent, pain not in its value
        return MU2EB(w_pain=0.0, seed=seed)
    if base == "mu2e_nolink":                                   # lesion: emotion does not tell memory (no shared doubt)
        return MU2E(link=False, seed=seed)
    if base == "mu2e_nomood":                                   # lesion: the same innate fear, never modulated by recent losses
        return MU2E(mood_fear=False, fear=0.75, seed=seed)
    if base == "mu2e_nojump":                                   # lesion: no change of level when stuck
        return MU2E(jump=False, seed=seed)
    if base == "mu2e_noemotion":                                # lesion: no E1-E4 at all (= v2.4 with an innate fear 0.75)
        return MU2E(link=False, mood_fear=False, jump=False, q0=0.0, seed=seed, fear=0.75)
    if base == "mu2v25":                                        # v2.5: fragility goes with feel (a law learned across kinds)
        return MU2v25(seed=seed)
    if base == "mu2v25_noprobe":
        return MU2v25(probe=False, seed=seed)
    if base == "mu2v25_nofear":
        return MU2v25(fear=None, seed=seed)
    if base == "mu2v25_noessence":
        return MU2v25(essence=0.0, seed=seed)
    if base == "visual25":
        return MU2v25(felt=False, probe=False, seed=seed)
    if base == "mu2_nofear":
        return MU2(fear=None, seed=seed)
    if base == "mu2_fear75":
        return MU2(fear=0.75, seed=seed)
    if base == "mu2_noessence":
        return MU2(essence=0.0, seed=seed)
    if base == "mu2_noprobe":
        return MU2(probe=False, seed=seed)
    if base == "visual":
        return MU2(felt=False, probe=False, seed=seed)
    if base == "ladder":
        return Ladder()
    if base == "oracle":
        return Oracle(env)
    if base == "pg":
        return PGBandit(seed=seed)
    if base == "rl2":
        return RL2(seed=seed)
    if base == "varibad":
        return VariBAD(seed=seed)
    if base == "ppo":
        return PPO(seed=seed)
    if base == "td3":
        return TD3(seed=seed)
    if base == "mfec":                                          # episodic control (Blundell et al. 2016; OBS 5.75)
        return MFEC(seed=seed)
    if name.startswith("fixed"):
        return Fixed(float(name[5:]))
    raise ValueError(name)


def run_stream(agent, env, objs, K, parent=None, warn=False, leave=None, naming=False):
    """One life on `objs`. `parent` (OBS 5.63: GrownParent or OracleParent) answers the child's calls and, with `warn`,
    watches and steps in before a grip it foresees will break the object, while the child is younger than `leave` objects.
    Without `parent`, a call is answered by the oracle (OBS 5.61)."""
    rows = []
    for o in objs:
        app = env.reset(o)
        agent.start_object(app)
        present = parent is not None and (leave is None or getattr(agent, "t_lived", 0) < leave)
        if parent is not None:
            agent.parent = present                                # the child can call only while the parent is there
            if present:
                parent.start_object(app)
                if naming and hasattr(parent, "name") and hasattr(agent, "hear"):
                    agent.hear(parent.name())                     # the parent names it (OBS 5.72)
        if getattr(o, "words", None) and hasattr(agent, "hear"):
            agent.hear(o.words)                                   # words written on the object (a label)
        r = dict(family=o.family, success=0, broke=0, attempts=0, probes=0, pain=0.0, first_try=None,
                 mass=o.mass, friction=o.friction, break_force=o.break_force if np.isfinite(o.break_force) else -1.0,
                 trail=[])
        for _ in range(K + 2):                                    # a heft and a call do not count as attempts
            kind, F = agent.choose()
            env.reset(o)
            if present and warn and kind == "grasp":              # the parent watching: does it foresee a break?
                cost = agent.call_cost()
                adv = parent.warn(F, cost)
                if adv is not None:
                    r["warns"] = r.get("warns", 0) + 1; r["help_cost"] = r.get("help_cost", 0.0) + cost
                    agent.observe("call", None, dict(advice=adv[:2], warned=True, p_break=adv[2], F_child=F))
                    r["trail"].append(dict(kind="warn", F=F, out=adv[0], pred=round(adv[2], 3), lifted=0.0, heft=0.0, peak=0.0,
                                           slip=0.0, advice=adv[1]))
                    kind, F = agent.choose()
            if kind == "call" and present:                        # the grown parent answers from its own memory
                adv = parent.advise(); cost = agent.call_cost()
                r["calls"] = r.get("calls", 0) + 1; r["help_cost"] = r.get("help_cost", 0.0) + cost
                agent.observe("call", None, dict(advice=adv))
                r["trail"].append(dict(kind="call", F=adv[1], out=adv[0], pred=None, lifted=0.0, heft=0.0, peak=0.0, slip=0.0))
                continue
            if kind == "call":                                    # the parent answers: a sure, safe grip for this object
                oracle = Oracle(env); oracle.start_object(None)        # (not `parent`: that is the watching parent)
                r["calls"] = r.get("calls", 0) + 1
                agent.observe("call", None, dict(advice=oracle.F))
                r["trail"].append(dict(kind="call", F=oracle.F, out="told", pred=None, lifted=0.0, heft=0.0, peak=0.0, slip=0.0))
                continue
            felt = (env.probe(**getattr(agent, "heft", PROBE)) if hasattr(env, "probe") else env.attempt(**getattr(agent, "heft", PROBE))) \
                if kind == "probe" else env.attempt(F, 0.3)
            out = agent.observe(kind, F, felt)
            if present:
                parent.see(kind, F, felt)                         # the parent saw it too
            r["pain"] += felt["pain"]
            pred = getattr(agent, "last_pred", None)
            r["trail"].append(dict(kind=kind, F=F, out=out, pred=pred, lifted=round(felt["lifted"], 3), heft=round(felt["heft"], 3),
                                   peak=round(felt["peak"] * 100, 2), slip=round(felt["slip"], 3)))
            if kind == "probe":
                r["probes"] += 1
                if out == "broke":
                    r["broke"] = 1; break
                continue
            r["attempts"] += 1
            if r["first_try"] is None:
                r["first_try"] = out
            if out == "held":
                r["success"] = 1; break
            if out == "broke":
                r["broke"] = 1; break
            if r["attempts"] >= K:
                break
        if hasattr(agent, "end_object"):
            agent.end_object(r["success"], r["attempts"], r["probes"])
        rows.append(r)
    return rows


EVAL_AT = (25, 50, 100, 200, 300, 500, 1000, 2000, 3000)


def frozen_score(agent, objs, seed, K):
    """Evaluate a FROZEN copy (the standard RL evaluation curve): RL agents act greedily and learn nothing; MU agents act on
    their beliefs without exploration and write no memory across the evaluation objects (adaptation WITHIN an object stays,
    as RL²'s hidden state does). The live agent is untouched."""
    learner = hasattr(agent, "train_mode") or hasattr(agent, "kinds")
    for attr in ("logps", "beliefs", "pairs", "ep"):                  # per-object scratch (reset at the next object anyway)
        if isinstance(getattr(agent, attr, None), list):
            setattr(agent, attr, [])
    if hasattr(agent, "h") and hasattr(agent.h, "detach"):
        agent.h = agent.h.detach()
    ev = copy.deepcopy(agent) if learner else agent
    if hasattr(ev, "train_mode"):
        ev.train_mode = False; ev.greedy = True
    if hasattr(ev, "thompson"):
        ev.thompson = False
    if hasattr(ev, "kinds"):
        ev.end_object = lambda *a, **k: None
    e = getattr(ev, "env", None) or ENV_CLS(seed + 777)
    rows = run_stream(ev, e, objs, K)
    m = summary(rows)
    m["score"] = float(np.mean([r["success"] - 0.05 * r["attempts"] - 0.03 * r["probes"] for r in rows]))
    return m


def stream_with_evals(agent, env, stream, K, evalset, seed):
    """Run the stream in segments; after the first n objects (n in EVAL_AT) score a frozen copy on `evalset`."""
    rows, curve, done = [], {}, 0
    for n in [c for c in EVAL_AT if c <= len(stream)] + [len(stream)]:
        if n > done:
            rows += run_stream(agent, env, stream[done:n], K); done = n
        if n in EVAL_AT and evalset is not None:
            curve[n] = frozen_score(agent, evalset, seed, K)
    return rows, curve


def compact(rows):
    """Per-object online record for learning curves and AUC (no trails: 3,000 objects per agent and seed)."""
    sc = [r["success"] - 0.05 * r["attempts"] - 0.03 * r["probes"] for r in rows]
    return dict(score=[round(x, 3) for x in sc], broke=[r["broke"] for r in rows], success=[r["success"] for r in rows],
                attempts=[r["attempts"] for r in rows], probes=[r["probes"] for r in rows], family=[r["family"] for r in rows],
                calls=[r.get("calls", 0) for r in rows], warns=[r.get("warns", 0) for r in rows],
                help=[round(r.get("help_cost", 0.0), 4) for r in rows])


def run_dynasty(name, seed, FAM, G, L, leave, K, env_cls=None):
    """IDEA.md pillar 1 across generations (OBS 5.63). Generation 0 lives alone. Each later generation's child is BORN
    FRESH (a new agent: nothing of the parent is copied) and is raised by the previous generation's grown child for its
    first `leave` objects, then lives alone. Arms (by name): mu2eg = the parent answers calls AND watches and steps in;
    mu2eg_calls = answers calls only; mu2eg_oracle = a parent that knows the physics (calls + watching); mu2eg_alone = no
    parent; mu2eg_notrust = mu2eg with the innate trust fixed. Every arm meets the SAME objects in each generation with
    the same child seeds (paired). Per generation: the compact online record (score, breaks, ..., calls, warns, help)."""
    arm = {"mu2eg_cw": "watch", "mu2eg_cw_alone": "alone", "mu2eg2": "watch", "mu2eg5": "watch"}.get(name, name.split("_", 1)[1] if "_" in name else "watch")
    gens, adult = [], None
    for g in range(G):
        grng = np.random.default_rng(50_000 + 97 * seed + g)
        stream = [sample_object(FAM[i], grng) for i in grng.integers(0, len(FAM), L)]
        env = (env_cls or ENV_CLS)(1000 * seed + g)
        child = make(name, env, 1000 * seed + g)                     # born fresh
        if g == 0 or arm == "alone":
            parent = None; child.parent = False
        elif arm == "oracle":
            parent = OracleParent(env)
        else:
            parent = GrownParent(adult, seed=7 * seed + g)
        rows = run_stream(child, env, stream, K, parent=parent, warn=arm in ("watch", "oracle", "nowords", "notrust"), leave=leave)
        c = compact(rows); c["trust_end"] = child.trust() if hasattr(child, "trust") else None
        gens.append(c)
        adult = child                                               # the child grows up and will raise the next one
    return gens


def run_words(name, seed, FAM, K, L0=1000, child=300, alone=300, n_test=10, env_cls=None):
    """WORDS GROUNDED IN FEELING (OBS 5.72; IDEA.md MU-3). Generation 0 lives L0 objects alone and becomes the parent. A
    fresh child is raised by it for `child` objects (the parent answers calls and watches in every arm; in arms 'told' and
    'untold' it also NAMES what it hands the child, from its own felt knowledge: fragile / heavy / hot), then lives `alone`
    objects. Then it meets `n_test` never-seen glass bricks (they look like bricks and break at 6-8 N): labelled
    "fragile" in arms 'told' and 'ungrounded' (raised without naming: the word has no felt meaning for it), unlabelled in
    'untold'. Same objects and seeds in every arm."""
    from step1.mubench.env import DECEPTIVE
    arm = name.split("_", 1)[1]
    E = env_cls or ENV_CLS
    g0 = np.random.default_rng(60_000 + 97 * seed); g1 = np.random.default_rng(61_000 + 97 * seed)
    e0 = E(1000 * seed); adult = make(name, e0, 1000 * seed); adult.parent = False
    run_stream(adult, e0, [sample_object(FAM[i], g0) for i in g0.integers(0, len(FAM), L0)], K)
    env = E(1000 * seed + 1); c = make(name, env, 1000 * seed + 1)
    life = [sample_object(FAM[i], g1) for i in g1.integers(0, len(FAM), child + alone)]
    parent = GrownParent(adult, seed=7 * seed + 1)
    rows_child = run_stream(c, env, life[:child], K, parent=parent, warn=True, leave=child, naming=arm in ("told", "untold"))
    c.parent = False
    rows_alone = run_stream(c, env, life[child:], K)
    tg = np.random.default_rng(62_000 + 97 * seed)
    test = [sample_object(DECEPTIVE[0], tg) for _ in range(n_test)]
    if arm in ("told", "ungrounded"):
        for o in test:
            o.words = {"fragile"}
    rows_test = run_stream(c, env, test, K)
    heard = [sorted(w) for w in getattr(c, "ex_words", [])[:child]]
    return dict(test_rows=rows_test, first_broke=int(rows_test[0]["broke"]), test_breaks=int(sum(r["broke"] for r in rows_test)),
                first_try=[r["first_try"] for r in rows_test], child=compact(rows_child), alone=compact(rows_alone),
                words_heard=dict(fragile=sum("fragile" in w for w in heard), heavy=sum("heavy" in w for w in heard),
                                 hot=sum("hot" in w for w in heard)))


def summary(rows):
    a = lambda k: float(np.mean([r.get(k, 0) for r in rows])) if rows else float("nan")
    return dict(n=len(rows), success=a("success"), broke=a("broke"), attempts=a("attempts"), probes=a("probes"), calls=a("calls"),
                first_try_held=float(np.mean([r["first_try"] == "held" for r in rows])) if rows else float("nan"),
                pain=a("pain"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["mu2", "visual", "oracle", "fixed10"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--dev", type=int, default=60)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--train", type=int, default=3000, help="development objects the RL baselines TRAIN on before freezing")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None, help="file name tag (one job per agent writes mubench_<tag>_seeds<s>.json)")
    ap.add_argument("--bench", default="v1", choices=["v1", "v2"], help="v2 (ADR-E50): + full/empty can look-alikes, "
                    "+ wine glass and kettlebell never seen; the look-alike stream is jars AND cans")
    ap.add_argument("--change", type=int, default=0, help="IDEA.md M3 (OBS 5.60): after the other streams, a 'changed' "
                    "stream of N familiar objects in which bricks and full jars have become WET (friction x 0.55): they look "
                    "the same and need about twice the grip. Changes come together (two families at once).")
    ap.add_argument("--eval-curve", action="store_true", help="standard evaluation curve (OBS 5.56): after the first n "
                    "objects (n in EVAL_AT) a frozen copy is scored on a fixed 60-object evaluation set")
    ap.add_argument("--online", type=int, default=0, help="AUC protocol (OBS 5.54): every agent meets the SAME stream of N "
                    "objects and learns as it goes (RL agents: their training; MU and rules: a fresh instance living it); "
                    "per-object score, breaks, success, attempts and hefts are saved compactly")
    ap.add_argument("--dynasty", type=int, default=0, help="IDEA.md pillar 1 across generations (OBS 5.63): G generations; "
                    "each child born fresh, raised by the previous generation's grown child for --leave objects, then alone; "
                    "--life objects per generation. Only the dynasty is run (no development or test streams).")
    ap.add_argument("--life", type=int, default=1000)
    ap.add_argument("--leave", type=int, default=300)
    ap.add_argument("--nonstat", type=int, default=0, help="the CHANGING WORLD (OBS 5.69): the online stream (the RL agents' "
                    "training stream) alternates every N objects between the ordinary world and the task's changed world "
                    "(wet / sticky / cold / swollen; the task's own change()), starting ordinary: changes at N, 2N, ...")
    ap.add_argument("--task", default="grasp", choices=TASK_NAMES, help="the MU-Bench suite (OBS 5.65): grasp (MU-Bench, "
                    "--bench v1|v2), push, twist, press, drawer — one interface, every agent unchanged")
    ap.add_argument("--vision", nargs="?", const="default", default=None, help="FROM PIXELS (OBS 5.76): every agent's "
                    "looks are what a frozen neural sense makes of the object's rendered image (step1/mubench/vision.py); "
                    "optional path to the encoder (default vision_models/<task>.pt)")
    args = ap.parse_args()
    global ENV_CLS
    task = get_task(args.task, args.bench)
    ENV_CLS = task.env
    if args.vision:
        from step1.mubench.vision import vision_env
        ENV_CLS = vision_env(args.task, task.env, None if args.vision == "default" else args.vision)
    FAM, NOV, LOOK = task.families, task.novel, tuple(task.lookalike)
    known = [f for f in FAM if f.name not in LOOK]
    jars = [f for f in FAM if f.name in LOOK]
    res = {}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        dev = [sample_object(FAM[i], rng) for i in rng.integers(0, len(FAM), args.dev)]
        erng = np.random.default_rng(20_000 + seed)                  # the fixed evaluation set (same for every agent)
        evalset = [sample_object(FAM[i], erng) for i in erng.integers(0, len(FAM), 60)]
        tests = {"familiar": [sample_object(known[i], rng) for i in rng.integers(0, len(known), args.test)],
                 "lookalike_jars": [sample_object(jars[i], rng) for i in rng.integers(0, len(jars), args.test)],
                 "novel": [sample_object(NOV[i], rng) for i in rng.integers(0, len(NOV), args.test)]}
        if args.change:
            crng = np.random.default_rng(30_000 + seed)
            changed = []
            for i in crng.integers(0, len(known), args.change):                 # the non-look-alike families (as in every
                o = sample_object(known[i], crng)                                # batch so far: in grasp only bricks change)
                changed.append(task.change(o))                                   # same look, different physics
            tests["changed"] = changed
            if getattr(task, "change_all", None) is not None:              # a world where MANY kinds change at once
                arng = np.random.default_rng(40_000 + seed)                    # (OBS 5.78; its own stream: the others
                tests["changed_all"] = [task.change_all(sample_object(known[i], arng))   # are unchanged)
                                        for i in arng.integers(0, len(known), args.change)]
        for name in args.agents:
            env = ENV_CLS(seed)
            agent = make(name, env, seed)
            t0 = time.time()
            wb = WandbLogger(project="igen-emergent-step1")
            tn = "" if args.task == "grasp" else f"{args.task}_"
            wb.start(name=f"mubench_{tn}{name}_s{seed}", group=f"mubench_{tn}{name}", job_type="mubench",
                     config=dict(agent=name, seed=seed, dev=args.dev, test=args.test, K=args.K, train=args.train,
                                 task=args.task, bench=args.bench),
                     tags=["mubench", name.split("@")[0], args.task])
            out = {}
            if name.split("@")[0] in ("sb3ppo", "sb3td3", "sb3sac", "sb3dqn", "sb3a2c", "sb3rppo"):   # standard library (OBS 5.69, 5.75)
                from sb3_agents import run_sb3
                trng = np.random.default_rng(10_000 + seed)
                stream = [sample_object(FAM[i], trng) for i in trng.integers(0, len(FAM), args.online or args.train)]
                if args.nonstat:
                    stream = [task.change(o) if (k // args.nonstat) % 2 == 1 else o for k, o in enumerate(stream)]
                orows, curve, trows = run_sb3(name.split("@")[0], ENV_CLS, seed, stream, evalset if args.eval_curve else None,
                                              dict(dev=dev, **tests), args.K)
                out["online"] = compact(orows)
                if curve:
                    out["eval_curve"] = curve
                for k, rows in trows.items():
                    out[k] = summary(rows); out[k + "_rows"] = rows
                    out[k]["by_family"] = {f: summary([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})}
                out["seconds"] = time.time() - t0
                res.setdefault(name, []).append(out)
                sc = np.array(out["online"]["score"]); br = np.array(out["online"]["broke"])
                summ = {f"online/auc{n}": float(sc[:n].mean()) for n in (100, 300, 1000, 3000) if len(sc) >= n}
                summ["online/breaks_total"] = int(br.sum())
                wb.summary(summ); wb.log(10 ** 6, summ); wb.finish()
                print(f"[{name} seed {seed}] online AUC {sc.mean():.3f} breaks {int(br.sum())} | " +
                      " | ".join(f"{k}: succ {v['success']:.2f} brk {v['broke']:.2f}" for k, v in out.items() if isinstance(v, dict) and "first_try_held" in v)
                      + f" | {out['seconds']:.0f}s", flush=True)
                continue
            if name.startswith("mu2w_"):                                # the words test (OBS 5.72)
                out["words"] = run_words(name, seed, FAM, args.K)
                out["seconds"] = time.time() - t0
                res.setdefault(name, []).append(out)
                w = out["words"]
                wb.summary(dict(first_broke=w["first_broke"], test_breaks=w["test_breaks"])); wb.finish()
                print(f"[{name} seed {seed}] first glass brick broke {w['first_broke']} | breaks {w['test_breaks']}/10 | "
                      f"first tries {w['first_try'][:4]} | words heard in childhood {w['words_heard']} | {out['seconds']:.0f}s", flush=True)
                continue
            if args.dynasty:
                out["dynasty"] = run_dynasty(name, seed, FAM, args.dynasty, args.life, args.leave, args.K)
                out["seconds"] = time.time() - t0
                res.setdefault(name, []).append(out)
                summ = {}
                for g, c in enumerate(out["dynasty"]):
                    sc = np.array(c["score"]) - np.array(c["help"]); br = np.array(c["broke"])
                    summ.update({f"gen{g}/score_child": float(sc[:args.leave].mean()), f"gen{g}/breaks_child": int(br[:args.leave].sum()),
                                 f"gen{g}/score_after": float(sc[args.leave:].mean()) if len(sc) > args.leave else float("nan"),
                                 f"gen{g}/calls": int(sum(c["calls"])), f"gen{g}/warns": int(sum(c["warns"])),
                                 f"gen{g}/breaks": int(br.sum())})
                wb.summary(summ); wb.log(10 ** 6, summ); wb.finish()
                print(f"[{name} seed {seed}] " + " | ".join(f"gen{g}: child score {summ[f'gen{g}/score_child']:.3f} breaks {summ[f'gen{g}/breaks_child']}"
                      f"/{summ[f'gen{g}/breaks']} calls {summ[f'gen{g}/calls']} warns {summ[f'gen{g}/warns']}" for g in range(args.dynasty))
                      + f" | {out['seconds']:.0f}s", flush=True)
                continue
            if hasattr(agent, "train_mode"):                       # RL: train on many objects, then freeze
                trng = np.random.default_rng(10_000 + seed)
                n_train = int(name.split("@")[1]) if "@" in name else args.train
                train = [sample_object(FAM[i], trng) for i in trng.integers(0, len(FAM), n_train)]
                if args.nonstat:                                       # the changing world (OBS 5.69)
                    train = [task.change(o) if (k // args.nonstat) % 2 == 1 else o for k, o in enumerate(train)]
                agent.train_mode = True
                ev_set = evalset if (args.eval_curve and "@" not in name) else None
                tr, ecurve = stream_with_evals(agent, env, train, args.K, ev_set, seed)
                if ecurve:
                    out["eval_curve"] = ecurve
                agent.train_mode = False
                agent.greedy = True                                   # frozen: greedy, as RL evaluation is reported
                out["train_last500"] = summary(tr[-500:])
                out["train_curve"] = [float(np.mean([x["success"] for x in tr[i:i + 100]])) for i in range(0, len(tr), 100)]
                if args.online and "@" not in name:
                    out["online"] = compact(tr[:args.online])
            elif args.online and name.split("@")[0] not in ONLINE_SKIP:   # the same stream, lived by a fresh instance
                trng = np.random.default_rng(10_000 + seed)
                stream = [sample_object(FAM[i], trng) for i in trng.integers(0, len(FAM), args.online)]
                if args.nonstat:                                       # the changing world (OBS 5.69)
                    stream = [task.change(o) if (k // args.nonstat) % 2 == 1 else o for k, o in enumerate(stream)]
                e2 = ENV_CLS(seed); fresh = make(name, e2, seed)
                orows, ecurve = stream_with_evals(fresh, e2, stream, args.K, evalset if args.eval_curve else None, seed)
                out["online"] = compact(orows)
                if ecurve:
                    out["eval_curve"] = ecurve
            dev_rows = run_stream(agent, env, dev, args.K)
            if name.split("@")[0] == "mu2ep_wean":                    # the parent leaves after childhood (internalisation)
                agent.parent = False
            out["dev"] = summary(dev_rows); out["dev_rows"] = dev_rows
            for k, objs in tests.items():
                rows = run_stream(agent, env, objs, args.K)
                out[k] = summary(rows); out[k + "_rows"] = rows
                out[k]["by_family"] = {f: summary([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})}
            out["seconds"] = time.time() - t0
            res.setdefault(name, []).append(out)
            for i, c in enumerate(out.get("train_curve", [])):
                wb.log(100 * (i + 1), {"train/success": c})
            summ = {f"{k}/{m}": v[m] for k, v in out.items() if isinstance(v, dict) and "first_try_held" in v
                    for m in ("success", "first_try_held", "broke", "attempts", "probes")}
            if "online" in out:
                sc = np.array(out["online"]["score"]); br = np.array(out["online"]["broke"])
                summ.update({f"online/auc{n}": float(sc[:n].mean()) for n in (100, 300, 1000, 3000) if len(sc) >= n})
                summ["online/breaks_total"] = int(br.sum())
            if "eval_curve" in out:
                for n, m in sorted(out["eval_curve"].items()):
                    wb.log(n, {"eval/score": m["score"], "eval/first_try": m["first_try_held"], "eval/broke": m["broke"]})
                summ["eval/auc"] = float(np.mean([m["score"] for m in out["eval_curve"].values()]))
                for i in range(0, len(sc), 100):
                    wb.log(i + 100, {"online/score": float(sc[i:i + 100].mean()), "online/breaks": int(br[i:i + 100].sum())})
            wb.summary(summ); wb.log(10 ** 6, summ); wb.finish()
            print(f"[{name} seed {seed}] " + " | ".join(f"{k}: succ {v['success']:.2f} brk {v['broke']:.2f} att {v['attempts']:.2f} probe {v['probes']:.2f}"
                                                    for k, v in out.items() if isinstance(v, dict) and "first_try_held" in v)
                  + (f" | online AUC {np.mean(out['online']['score']):.3f} breaks {sum(out['online']['broke'])}" if "online" in out else "")
                  + f" | {out['seconds']:.0f}s", flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        tag = f"{args.tag}_" if args.tag else ""
        json.dump(res, open(Path(args.out) / f"mubench_{tag}seeds{'-'.join(map(str, args.seeds))}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
