"""Local gates for ADR-E38 before any GPU time (math/05, math/06).

U  Uncertainty properties (math/05 P1-P5) on the real Grounding module.
V4 Carry-over: with the child's learning FROZEN (no PPO step, no grounding update) run lesson (3
   rollouts, shaping k) -> clear gifts -> test (2 rollouts, unshaped). The test-level difference between
   k = max and k = 0 on paired seeds is pure world carry-over, i.e. what the parent could gain WITHOUT
   teaching anything. It must be small against seed noise, or the test-phase reward is gameable.

Run: PYTHONPATH=. python scripts/shaping_gates.py [--ckpt results/.../emergent_seed0.pt] [--seeds 8]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.config import WorldConfig, default_config_path, N_PLANES   # noqa: E402
from step1.world.batched import BatchedWorld                          # noqa: E402
from step1.agent.child import ChildEmergent                           # noqa: E402
from step1.agent.grounding import Grounding                           # noqa: E402


def uncertainty_props() -> dict:
    g = Grounding(4, "cpu", uncertainty=True)
    out = {"P2_untouched_is_1": bool(torch.allclose(g.U()[:, 1:], torch.ones(4, N_PLANES - 1)))}
    # consistent contacts every step on row 1 for env 0: m -> 0, age stays 0
    for _ in range(60):
        upd = torch.zeros(4, N_PLANES, dtype=torch.bool); upd[0, 1] = True
        dn = torch.zeros(4, N_PLANES); dn[0, 1] = 0.5 * (0.7 ** _)       # geometrically shrinking surprise
        g.m = torch.where(upd, 0.7 * g.m + 0.3 * dn, g.m)
        g.age = torch.where(upd, torch.zeros_like(g.age), g.age + 1.0)
    u_cons = float(g.U()[0, 1])
    out["P4_consolidated_low"] = u_cons < 0.05
    ages = [0, 100, 346, 1000]
    us = []
    for a in ages:
        g.age[0, 1] = float(a); us.append(float(g.U()[0, 1]))
    out["P3_monotone_in_age"] = all(x <= y + 1e-7 for x, y in zip(us, us[1:]))
    out["P5_half_after_346"] = us[2] >= 0.49
    U = g.U()
    out["P1_range"] = bool(((U >= 0) & (U <= 1)).all())
    out["values"] = dict(consolidated=u_cons, by_age=dict(zip(ages, us)))
    return out


def uncertainty_v2_props() -> dict:
    """math/05 §6: relative surprise. Steady outcome noise reads low; a real change in what an object does
    reads high; untouched is still 1."""
    g = Grounding(1, "cpu", uncertainty=True, unc_mode="rel")
    out = {"v2_untouched_is_1": bool(torch.allclose(g.U()[0, 1:], torch.ones(N_PLANES - 1)))}
    rng = np.random.default_rng(0)
    upd = torch.zeros(1, N_PLANES, dtype=torch.bool); upd[0, 1] = True
    def feed(x):
        dn = torch.zeros(1, N_PLANES); dn[0, 1] = float(x)
        g.m = torch.where(upd, (1 - g.unc_beta) * g.m + g.unc_beta * dn, g.m)
        g.ms = torch.where(upd, (1 - g.unc_beta_slow) * g.ms + g.unc_beta_slow * dn, g.ms)
        g.age = torch.where(upd, torch.zeros_like(g.age), g.age + 1.0)
    for _ in range(400):                                  # steady but noisy outcomes (like food)
        feed(abs(rng.normal(0.25, 0.08)))
    steady = [float(g.U()[0, 1])]
    for _ in range(100):
        feed(abs(rng.normal(0.25, 0.08))); steady.append(float(g.U()[0, 1]))
    for _ in range(3):                                    # what the object does changes
        feed(abs(rng.normal(0.9, 0.08)))
    jump = float(g.U()[0, 1])
    out["v2_steady_noise_low"] = float(np.mean(steady)) < 0.25
    out["v2_change_high"] = jump > 10 * float(np.mean(steady)) and jump > 0.3
    out["v2_values"] = dict(steady_mean=float(np.mean(steady)), steady_p95=float(np.percentile(steady, 95)), after_change=jump)
    # the v1 definition on the same stream, for the record
    g1 = Grounding(1, "cpu", uncertainty=True, unc_mode="abs"); g1.m[0, 1] = 0.25; g1.age[0, 1] = 0.0
    out["v1_on_same_steady_stream"] = float(g1.U()[0, 1])
    return out


def carry_over(cfg_path: str, ckpt: str | None, seeds: int, B: int = 128, n_test: int = 3) -> dict:
    raw = yaml.safe_load(open(cfg_path)); acfg = dict(raw["child"]); acfg["grounding"] = {**acfg["grounding"], "uncertainty": ckpt is None}   # an old checkpoint has no U input
    T = int(raw["world"]["rollout_len"])
    wcfg = WorldConfig.from_yaml(cfg_path, dict(shaping=True, inv_switch_prob=1.0 / 1500))
    snap = torch.load(ckpt, weights_only=False)["child"] if ckpt else None
    res, per_roll = {}, {}
    for label, k in (("k0", (0.0, 0.0, 0.0)), ("kmax", (0.25, 0.25, 0.9))):
        lv, pr = [], []
        for s in range(seeds):
            w = BatchedWorld(wcfg, B, seed=1000 + s)
            child = ChildEmergent(acfg, w, seed=77, rollout_len=T)        # same weights for every seed and k
            if snap is not None:
                child.load(snap)
            child.grounding.frozen = True
            child.attach(w.reset(1000 + s))
            w.set_shaping(*k)
            for _ in range(3):
                child.rollout(w)                                            # lesson: no learning at all
            w.clear_gifts(); w.set_shaping(0.0, 0.0, 0.0)
            test = [float(-child.rollout(w)["Dtil"].mean()) for _ in range(n_test)]
            lv.append(float(np.mean(test))); pr.append(test)
        res[label] = lv; per_roll[label] = np.array(pr)
    d = np.array(res["kmax"]) - np.array(res["k0"])
    noise = float(np.std(res["k0"]))
    dr = per_roll["kmax"] - per_roll["k0"]                               # (seeds, n_test)
    return dict(per_test_rollout_diff=dr.mean(0).tolist(), per_test_rollout_sd=dr.std(0).tolist(), k0=float(np.mean(res["k0"])), kmax=float(np.mean(res["kmax"])), paired_diff_mean=float(d.mean()),
                paired_diff_sd=float(d.std()), seed_noise=noise, per_seed_diff=d.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_config_path()))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seeds", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(4)
    up = uncertainty_props(); print("U:", json.dumps(up))
    up.update(uncertainty_v2_props()); print("U v2:", json.dumps({k: v for k, v in up.items() if k.startswith("v")}))
    co = carry_over(a.config, a.ckpt, a.seeds); print("V4:", json.dumps(co))
    ok_u = all(v for k, v in up.items() if isinstance(v, bool))
    print("\nGATE U :", "PASS" if ok_u else "FAIL")
    scored = co["per_test_rollout_diff"][1:]
    print(f"V4 per test rollout: {[round(x, 4) for x in co['per_test_rollout_diff']]} (sd {[round(x, 4) for x in co['per_test_rollout_sd']]}); "
          f"the parent is scored on rollouts 2..: carry-over there {np.mean(scored):+.4f}")
    print(f"GATE V4: scored carry-over {np.mean(scored):+.4f} (all test rollouts incl. washout {co['paired_diff_mean']:+.4f}); "
          f"compare against the G1 headroom measured on the box — pass if |carry-over| < headroom / 3")
    json.dump(dict(uncertainty=up, carry_over=co), open("results/shaping_gates.json", "w"), indent=1)


if __name__ == "__main__":
    main()
