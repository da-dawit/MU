"""Turn a sweep directory into the OBS §5 tables (markdown) plus a compact JSON summary.
Run: PYTHONPATH="Step 1" python "Step 1/scripts/report_sweep.py" results/sweep1_remote"""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np


def load(d: Path):
    rows = []
    for arm_dir in sorted(p for p in d.iterdir() if p.is_dir() and p.name != "logs"):
        for jf in sorted(arm_dir.glob("*_seed*.json")):
            if jf.name.endswith(("_criteria.json", "_probes.json")):
                continue
            res = json.load(open(jf))
            stem = jf.name[:-5]
            crit = json.load(open(arm_dir / f"{stem}_criteria.json")) if (arm_dir / f"{stem}_criteria.json").exists() else None
            probes = (crit or {}).get("probes") or (json.load(open(arm_dir / f"{stem}_probes.json")) if (arm_dir / f"{stem}_probes.json").exists() else None)
            rows.append(dict(arm=arm_dir.name, seed=res["seed"], res=res, crit=crit, probes=probes))
    return rows


def ms(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (float("nan"), float("nan"), 0)


def fmt(m, s):
    return "—" if np.isnan(m) else f"{m:+.3f} ± {s:.3f}"


def main(d):
    rows = load(Path(d))
    arms = sorted({r["arm"] for r in rows})
    out = {}
    print("### 5.1 Performance (deployed child, sampled policy, held-out world)\n")
    print("| arm | n | level | mean life | deaths/rollout | per-gen best (mean over seeds) |")
    print("|---|---|---|---|---|---|")
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        lv = ms([r["res"]["deployed"]["level"] for r in rs]); life = ms([r["res"]["deployed"]["mean_life"] for r in rs])
        de = ms([r["res"]["deployed"]["deaths"] / max(1, r["res"]["config"]["B"]) * 64 for r in rs])
        G = max(len(r["res"]["per_gen"]) for r in rs)
        pg = [np.mean([r["res"]["per_gen"][g]["perf"] for r in rs if len(r["res"]["per_gen"]) > g]) for g in range(G)]
        print(f"| {a} | {len(rs)} | {fmt(*lv[:2])} | {life[0]:.0f} ± {life[1]:.0f} | {de[0]:.1f} | {' → '.join(f'{v:+.3f}' for v in pg)} |")
        out[a] = dict(n=len(rs), level=lv, life=life, per_gen=pg)
    print("\n### 5.2 Emergence criteria on z (pass count of n; statistic mean ± std)\n")
    print("| arm | C1 slow: ρ_u(20), ρ_logits | C2 gain nats | C3 partial |corr| | C4 d: switch / contact / bm-spike | C5 clamp effect, hunger-dependence removed by shuffle | passes C1/C2/C3/C4/C5 |")
    print("|---|---|---|---|---|---|---|")
    for a in arms:
        rs = [r for r in rows if r["arm"] == a and r["crit"]]
        if not rs:
            continue
        c1 = ms([r["crit"]["C1"]["rho_u"] for r in rs]); c1l = ms([r["crit"]["C1"]["rho_logits"] for r in rs])
        c2 = ms([r["crit"]["C2"]["gain_nats"] for r in rs]); c3 = ms([r["crit"]["C3"].get("abs_partial_corr", r["crit"]["C3"].get("abs_corr")) for r in rs])
        c4 = {k: ms([r["crit"]["C4"][k]["cohens_d"] for r in rs]) for k in ("regime_switch", "hazard_contact", "body_model_error_spike")}
        pr = [r["probes"] for r in rs if r["probes"]]
        c5e = ms([p["C5"]["clamp_rel_effect"] for p in pr]); c5l = ms([p["C5"].get("hunger_dependence", {}).get("removed_frac", p["C5"]["lesion_survival_drop"]) for p in pr])
        passes = [sum(int(r["crit"][c]["passed"]) for r in rs) for c in ("C1", "C2", "C3", "C4")] + [sum(int(p["C5"]["passed"]) for p in pr)]
        print(f"| {a} | {c1[0]:.2f} / {c1l[0]:.2f} | {fmt(*c2[:2])} | {c3[0]:.3f} ± {c3[1]:.3f} | "
              f"{c4['regime_switch'][0]:+.2f} / {c4['hazard_contact'][0]:+.2f} / {c4['body_model_error_spike'][0]:+.2f} | "
              f"{c5e[0]:.2f}, {c5l[0]:+.2f} | {'/'.join(str(p) for p in passes)} of {len(rs)} |")
        out[a].update(C1=c1, C2=c2, C3=c3, C4=c4, C5_effect=c5e, C5_lesion=c5l, passes=passes)
    print("\n### 5.3 Understanding probes (deployed child)\n")
    print("| arm | B3 life ratio 1st→2nd visit: plane_perm / action_perm / mirror | B4 novel contacts first3 → last3 (drop) | rest when injured vs healthy | approach hot side | food approach hungry / full | guarded approach hungry / full | P(move) hungry / full |")
    print("|---|---|---|---|---|---|---|---|")
    for a in arms:
        pr = [r["probes"] for r in rows if r["arm"] == a and r["probes"]]
        if not pr:
            continue
        b3 = {k: ms([p["B3"][k]["life_ratio"] for p in pr])[0] for k in ("plane_perm", "action_perm", "mirror")}
        b3b = {k: ms([p["B3"][k].get("second_visit", np.nan) for p in pr])[0] for k in ("plane_perm", "action_perm", "mirror")}
        b4f = ms([p["B4"]["novel_first3"] for p in pr])[0]; b4l = ms([p["B4"]["novel_last3"] for p in pr])[0]; b4d = ms([p["B4"]["novel_drop_ratio"] for p in pr])[0]
        ri = ms([p["C5"]["base"]["rest_inj"] for p in pr])[0]; ro = ms([p["C5"]["base"]["rest_ok"] for p in pr])[0]; ap = ms([p["C5"]["base"]["approach"] for p in pr])[0]
        bh = lambda key: ms([p["C5"]["base"].get("behaviors", {}).get(key, np.nan) for p in pr])[0]
        print(f"| {a} | {b3['plane_perm']:.2f}→{b3b['plane_perm']:.2f} / {b3['action_perm']:.2f}→{b3b['action_perm']:.2f} / {b3['mirror']:.2f}→{b3b['mirror']:.2f} | {b4f:.1f} → {b4l:.1f} ({b4d:+.2f}) | {ri:.3f} vs {ro:.3f} | {ap:.3f} | "
              f"{bh('food_approach_hungry'):.2f} / {bh('food_approach_full'):.2f} | {bh('guarded_approach_hungry'):.2f} / {bh('guarded_approach_full'):.2f} | {bh('move_hungry'):.2f} / {bh('move_full'):.2f} |")
        out[a].update(B3=b3, B4=dict(first=b4f, last=b4l, drop=b4d), rest=(ri, ro), approach=ap)
    print("\n### 5.4 Belief about the invisible world (B5, from grounding tables)\n")
    print("| arm | food value believed: normal / poor regime | hazard harm believed: normal / fragile | corr(food value, poor) | corr(hazard harm, fragile) | pass |")
    print("|---|---|---|---|---|---|")
    for a in arms:
        rs = [r["crit"]["B5"] for r in rows if r["arm"] == a and r["crit"] and r["crit"].get("B5", {}).get("available")]
        if not rs:
            continue
        g = lambda k: ms([x.get(k, np.nan) for x in rs])[0]
        print(f"| {a} | {g('food_value_normal'):+.3f} / {g('food_value_poor'):+.3f} | {g('hazard_harm_normal'):+.3f} / {g('hazard_harm_fragile'):+.3f} | {g('corr_food_value_vs_poor'):+.2f} | {g('corr_hazard_harm_vs_fragile'):+.2f} | {sum(int(x.get('passed', False)) for x in rs)}/{len(rs)} |")
    # ---------------- verdict: the four questions this sweep exists to answer ----------------
    def arm(a):
        return [r for r in rows if r["arm"] == a]
    def crit(a, path, default=np.nan):
        vals = []
        for r in arm(a):
            d = r["crit"] or {}
            for k in path:
                d = (d or {}).get(k, {}) if isinstance(d, dict) else {}
            vals.append(d if isinstance(d, (int, float)) else default)
        return ms(vals)
    def prob(a, path, default=np.nan):
        vals = []
        for r in arm(a):
            d = r["probes"] or {}
            for k in path:
                d = (d or {}).get(k, {}) if isinstance(d, dict) else {}
            vals.append(d if isinstance(d, (int, float)) else default)
        return ms(vals)
    def one_sided(a, b, path, kind="crit", larger_is_more=True):
        """Is the statistic larger in arm a than arm b? Report both means and the seed-level gap."""
        fa = crit if kind == "crit" else prob
        ma, sa, na = fa(a, path); mb, sb, nb = fa(b, path)
        if np.isnan(ma) or np.isnan(mb):
            return None
        pooled = np.sqrt((sa ** 2 + sb ** 2) / 2) + 1e-9
        d = (ma - mb) / pooled
        return dict(a=ma, sa=sa, b=mb, sb=sb, cohens_d=d if larger_is_more else -d, n=(na, nb))

    print("\n## Verdict\n")
    A, NV, NG, VA = "all_pressures", "no_vulnerability", "no_grounding", "vanilla_ppo"
    have = {x for x in arms}

    print("**Q1. Does it know the invisible world?** (B5: does the grounded food value track the latent nutrition regime, and hazard harm the fragility regime)\n")
    for a in arms:
        rs = [r["crit"]["B5"] for r in arm(a) if r["crit"] and r["crit"].get("B5", {}).get("available")]
        if not rs: continue
        cf = ms([x.get("corr_food_value_vs_poor", np.nan) for x in rs]); ch = ms([x.get("corr_hazard_harm_vs_fragile", np.nan) for x in rs])
        npass = sum(int(x.get("passed", False)) for x in rs)
        print(f"- {a}: corr(food value, poor regime) = {cf[0]:+.2f} ± {cf[1]:.2f}; corr(hazard harm, fragile) = {ch[0]:+.2f} ± {ch[1]:.2f}; passed {npass}/{len(rs)} seeds")
    print("\n  Expected if it knows: food corr negative, hazard corr positive, in the arms where the regimes exist.\n")

    print("**Q2. Does behaviour follow that knowledge?** (B2: P(move) before vs after a switch into the poor / fragile regime; and food approach by hunger)\n")
    for a in arms:
        rs = [r["crit"]["B2"] for r in arm(a) if r["crit"] and r["crit"].get("B2", {}).get("behavior")]
        if rs:
            for key in ("into_poor_nutrition", "into_high_fragility"):
                ch = ms([x["behavior"][key]["move_change"] for x in rs if key in x.get("behavior", {})])
                if not np.isnan(ch[0]):
                    print(f"- {a}: P(move) change {key.replace('into_', 'after entering ')} = {ch[0]:+.3f} ± {ch[1]:.3f}")
        hh = prob(a, ["C5", "base", "behaviors", "food_approach_hungry"]); ff = prob(a, ["C5", "base", "behaviors", "food_approach_full"])
        if not np.isnan(hh[0]):
            print(f"- {a}: food approach hungry {hh[0]:.2f} vs full {ff[0]:.2f}  (hunger dependence {hh[0]-ff[0]:+.2f})")
    print("")

    print("**Q3. Is z the thing doing it?** (C5: clamp the energy direction of z; shuffle z to remove hunger dependence)\n")
    for a in arms:
        ce = prob(a, ["C5", "clamp_rel_effect"]); hr = prob(a, ["C5", "hunger_dependence", "removed_frac"])
        npass = sum(int((r["probes"] or {}).get("C5", {}).get("passed", False)) for r in arm(a))
        hd = prob(a, ["C5", "hunger_dependence", "base"])
        # recompute the "fraction removed" with a guard, from the saved base/shuffle values, so runs
        # produced before the guard existed are reported honestly (ratio is meaningless near hd~0)
        MIN_HD = 0.05
        rec = []
        for r in arm(a):
            h = ((r["probes"] or {}).get("C5", {}) or {}).get("hunger_dependence", {})
            b0, s0 = h.get("base", np.nan), h.get("shuffle", np.nan)
            rec.append((b0 - s0) / abs(b0) if (b0 == b0 and s0 == s0 and abs(b0) >= MIN_HD) else np.nan)
        hr = ms(rec)
        npass = sum(int(bool(((r["probes"] or {}).get("C5", {}) or {}).get("clamp_opposite"))
                        and (((r["probes"] or {}).get("C5", {}) or {}).get("clamp_rel_effect", 0) >= 0.30)
                        and (x == x and x >= 0.5))
                   for r, x in zip(arm(a), rec))
        if not np.isnan(ce[0]):
            hrs = "undefined (no hunger-dependent behaviour to remove)" if np.isnan(hr[0]) else f"{hr[0]:+.2f} (need >= 0.50)"
            print(f"- {a}: clamp effect {ce[0]:.2f} (need >= 0.30); base hunger dependence {hd[0]:+.2f}; removed by shuffle {hrs}; passed {npass}/{len(arm(a))}")
    print("")

    print("**Q4. Did body-grounding buy transfer?** (B3 life ratio on held-out surfaces, all_pressures vs no_grounding)\n")
    if A in have and NG in have:
        for kind in ("plane_perm", "action_perm", "mirror"):
            g = prob(A, ["B3", kind, "life_ratio"]); n = prob(NG, ["B3", kind, "life_ratio"])
            g2 = prob(A, ["B3", kind, "second_visit"]); n2 = prob(NG, ["B3", kind, "second_visit"])
            if not np.isnan(g[0]):
                print(f"- {kind:12s}: grounded {g[0]:.2f}→{g2[0]:.2f}  vs  no-grounding {n[0]:.2f}→{n2[0]:.2f}   (gap {g[0]-n[0]:+.2f} first visit)")
        b4 = prob(A, ["B4", "novel_drop_ratio"]); b4n = prob(NG, ["B4", "novel_drop_ratio"])
        print(f"- novel hazard contact drop: grounded {b4[0]:+.2f} vs no-grounding {b4n[0]:+.2f}")
    print("")

    print("**Q5. Emergence decision rule** (C3 anticipation and C4 at latent switches must be larger with pressures on than off)\n")
    if A in have and NV in have:
        for label, path in (("C3 partial |corr|", ["C3", "abs_partial_corr"]), ("C4 d at latent switch", ["C4", "regime_switch", "cohens_d"]),
                            ("C1 rho_u(20)", ["C1", "rho_u"]), ("C2 gain nats", ["C2", "gain_nats"])):
            t = one_sided(A, NV, path)
            if t:
                print(f"- {label}: pressures on {t['a']:+.3f} ± {t['sa']:.3f}  vs  vulnerability off {t['b']:+.3f} ± {t['sb']:.3f}   (Cohen's d {t['cohens_d']:+.2f})")
    if A in have and VA in have:
        t = one_sided(A, VA, ["C3", "abs_partial_corr"])
        if t:
            print(f"- C3 vs vanilla PPO (architecture baseline): {t['a']:+.3f} vs {t['b']:+.3f} (d {t['cohens_d']:+.2f})")
    print("\n### per-seed\n")
    print("| arm | seed | level | life | C1 | C2 | C3 | C4 | C5 | secs |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        c = r["crit"]; p = r["probes"]
        flags = [("✓" if c and c[k]["passed"] else "·") for k in ("C1", "C2", "C3", "C4")] + [("✓" if p and p["C5"]["passed"] else "·")]
        print(f"| {r['arm']} | {r['seed']} | {r['res']['deployed']['level']:+.3f} | {r['res']['deployed']['mean_life']:.0f} | {' | '.join(flags)} | {r['res']['seconds']:.0f} |")
    json.dump(out, open(Path(d) / "report_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/sweep1_remote")
