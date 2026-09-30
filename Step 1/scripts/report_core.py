"""The foundation verdict (math/12, amended 2026-09-30 after the pre-box review, OBS 5.38/5.39).

Reading order (every rule fixed before the batch):
  M0  manipulation check, per generation >= 1: early-life P(tend|cry) >= 0.5 x generation 0 AND >= 0.3, and
      P(tend|cry) - P(tend|silent) >= 0.2. If M0 fails, F2/F3/F6 are "no lineage caregiving" and are not scored.
  F1  NON-INFERIORITY vs plain PPO (one life each, equal experience): one-sided 90 % Welch lower bound of
      (core - plain) > -DELTA_w, DELTA_stable = 0.02, DELTA_flip = 0.01. Level = deployed traces, steps 256-1024
      (after the synchronized-reset transient). BATCH GATE: unless F1 passes in BOTH worlds, F2-F6 are NOT CLAIMABLE.
      Diagnostic: the same test for core_alone vs plain (core fails, alone passes => care-induced dependence).
  F2  honest infant distress in generations >= 1 (generation 0 = innate-prior generation, shown separately)
  F3  the cost pressure works: in every generation >= 1, first-fifth tending >= 0.3 and last fifth < 0.2 x first
  F4  (primary thesis test) the affect channel is used to adapt: sham-corrected difference-in-differences within core,
      [(poison - sham)_z intact - (poison - sham)_z off], window = bins 12-15 minus bins 4-7, paired dz > 0.8
  F5  frozen-weight adaptation vs plain: (poison - sham) with frozen weights AND belief tables, d > 0.8
  F6  (two-sided) lineage caregiver vs caregiver reset each generation: novel-hazard hits per contact, gens >= 1;
      scored only if the caregiver-free B4 novel_first3 probe agrees in direction
  F8  (descriptive, two-sided) what raising changes: core vs core_alone, deployed level, learning-curve AUC, need/damage in z
F2-F6 are separate replications; no family-wise claim. d is printed with a bootstrap 95 % CI.
Usage: PYTHONPATH=. python scripts/report_core.py results/core/runs"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, d          # noqa: E402

DELTA = {"stable": 0.02, "flip": 0.01}
PLAN = {"core": {"stable": 10, "flip": 7}, "plain": {"stable": 14, "flip": 14}, "core_alone": {"stable": 5, "flip": 5},
        "core_reset": {"stable": 5}}
T90 = {2: 1.89, 3: 1.64, 4: 1.53, 5: 1.48, 6: 1.44, 7: 1.41, 8: 1.40, 9: 1.38, 10: 1.37, 12: 1.36, 15: 1.34, 20: 1.33, 30: 1.31}


def t90(df):
    return T90[min(T90, key=lambda k: abs(k - df))]


def boot_ci(a, b, n=2000):
    rng = np.random.default_rng(0); a, b = np.asarray(a), np.asarray(b)
    s = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def level(root, arm, rs):
    """F1 level: deployed traces, steps 256-1024; falls back to the full deployed window if traces are absent."""
    out, fb = [], 0
    for r in rs:
        tf = sorted((Path(root) / arm).glob(f"*_seed{r['seed']}_traces.npz"))
        if tf:
            D = np.load(tf[0])["Dtil"]
            out.append(-float(D[256:1024].mean()) if D.shape[0] >= 512 else -float(D.mean()))
        else:
            out.append(r["deployed"]["level"]); fb += 1
    return np.array(out), fb


def gen_stat(r, key, lo, hi):
    out = []
    for gl in r["logs"]:
        n = max(e["u"] for e in gl) + 1
        v = [e[key] for e in gl if key in e and e[key] == e[key] and lo <= e["u"] / n < hi]
        out.append(float(np.mean(v)) if v else float("nan"))
    return np.array(out)


def adapt(root, arm, cond, stat="imp"):
    """per seed: 'imp' = mean(level bins 12-15) - mean(bins 4-7)  [256-step windows]; 'imp128' = the old L_late-L_early;
    'food' = food-stepping late - early; 'pre' = level before the switch"""
    out = {}
    for f in sorted((Path(root) / arm).glob("*_probes.json")):
        p = json.load(open(f)).get("ADAPT", {})
        if cond not in p:
            continue
        q = p[cond]; b = np.array(q["level_bins"])
        k = f.name.split("_seed")[1].split("_")[0]
        out[k] = {"imp": b[-4:].mean() - b[4:8].mean(), "imp128": q["L_late"] - q["L_early"],
                  "food": (q["food_step_late"] - q["food_step_early"]) if q["food_step_late"] == q["food_step_late"] else np.nan,
                  "pre": q["L_pre"]}[stat]
    return out


def paired(*ds):
    ks = sorted(set.intersection(*[set(x) for x in ds]))
    return [np.array([x[k] for k in ks]) for x in ds]


def V(ok):
    return "PASS" if ok else "FAIL"


def noninf(C, P, delta):
    diff = C.mean() - P.mean()
    vc, vp = C.var(ddof=1) / len(C), P.var(ddof=1) / len(P)
    se = np.sqrt(vc + vp)
    dfw = se ** 4 / (vc ** 2 / (len(C) - 1) + vp ** 2 / (len(P) - 1))
    lb = diff - t90(dfw) * se
    return diff, lb, lb > -delta


def m0_check(rs):
    tc = np.array([gen_stat(r, "tend_given_cry", 0, 0.3) for r in rs]); ts = np.array([gen_stat(r, "tend_given_silent", 0, 0.3) for r in rs])
    g = np.nanmean(tc, 0); s = np.nanmean(ts, 0)
    ok = tc.shape[1] > 1 and bool(np.all(g[1:] >= 0.5 * g[0]) and np.all(g[1:] >= 0.3) and np.all(g[1:] - s[1:] >= 0.2))
    return ok, g, s


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/core/runs"
    A = load(root)
    worlds = [w for w in ("stable", "flip") if f"core_{w}" in A]
    # ---------------- sample sizes
    for base, per in PLAN.items():
        for w, n in per.items():
            a = f"{base}_{w}"
            got = len(A.get(a, []))
            if got < n:
                print(f"WARNING: {a} has n={got}, planned {n}")
    # ---------------- F1 first, both worlds (batch gate)
    f1 = {}
    L = {}
    for w in worlds:
        for base in ("core", "core_alone", "core_reset", "plain"):
            a = f"{base}_{w}"
            if a in A:
                L[a], fb = level(root, a, A[a])
                if fb:
                    print(f"note: {a}: {fb} runs without traces, full-window level used")
        c, p = f"core_{w}", f"plain_{w}"
        if c in L and p in L:
            diff, lb, ok = noninf(L[c], L[p], DELTA[w]); f1[w] = ok
            print(f"F1 [{w}] core {L[c].mean():+.4f} (n={len(L[c])}) vs plain {L[p].mean():+.4f} (n={len(L[p])}): diff {diff:+.4f}, "
                  f"90% one-sided LB {lb:+.4f} vs -{DELTA[w]} -> {'NON-INFERIOR within ' + str(DELTA[w]) if ok else 'FAIL'}")
            al = f"core_alone_{w}"
            if al in L:
                d2, lb2, ok2 = noninf(L[al], L[p], DELTA[w])
                print(f"   diagnostic core_alone vs plain: diff {d2:+.4f}, LB {lb2:+.4f} -> {V(ok2)}"
                      + ("   => core fails but alone passes: CARE-INDUCED DEPENDENCE" if (not ok and ok2) else ""))
        else:
            print(f"F1 [{w}] NOT EVALUATED (missing core or plain)")
            f1[w] = False
    gate = len(f1) == 2 and all(f1.values())
    print(f"\nBATCH GATE (F1 in both worlds): {V(gate)}" + ("" if gate else "  -> F2-F6 below are printed as NOT CLAIMABLE"))
    tag = "" if gate else "  [NOT CLAIMABLE: F1 gate]"
    for w in worlds:
        core, alone, plain, reset = (f"core_{w}", f"core_alone_{w}", f"plain_{w}", f"core_reset_{w}")
        print(f"\n==================== {w.upper()} WORLD ====================")
        for a in (core, alone, reset, plain):
            if a in A:
                life = np.mean([r["deployed"]["mean_life"] for r in A[a]])
                print(f"{a:20s} n={len(A[a])}  level(256-1024) {L[a].mean():+.4f} ± {L[a].std(ddof=1) if len(L[a]) > 1 else 0:.4f}   life {life:6.1f}")
        m0, g, s = m0_check(A[core])
        print(f"M0 lineage caregiving: early P(tend|cry) by gen {np.round(g, 3).tolist()}, P(tend|silent) {np.round(s, 3).tolist()} -> {V(m0)}")
        if reset in A:
            _, gr, sr = m0_check(A[reset])
            print(f"   (reset arm, for reference: {np.round(gr, 3).tolist()})")
        mtag = tag + ("" if m0 else "  [M0 failed: not scored]")
        # F2
        if alone in A:
            hc = lambda r: gen_stat(r, "cry_needy", 0, 0.3) - gen_stat(r, "cry_sated", 0, 0.3)
            E = np.array([hc(r) for r in A[core]]); N = np.array([hc(r) for r in A[alone]])
            Eg, Ng = np.nanmean(E[:, 1:], 1), np.nanmean(N[:, 1:], 1)
            lo, hi = boot_ci(Eg, Ng)
            inj = lambda r: gen_stat(r, "cry_hurt", 0, 0.3) - gen_stat(r, "cry_unhurt", 0, 0.3)
            I = np.array([inj(r) for r in A[core]])
            print(f"F2 honest infant distress, gens>=1: core {Eg.mean():+.3f} vs alone {Ng.mean():+.3f}, d {d(Eg, Ng):+.2f} "
                  f"(diff 95% CI [{lo:+.3f}, {hi:+.3f}]) -> {V(d(Eg, Ng) > 0.8)}{mtag}")
            print(f"   gen 0 (innate-prior generation): core {np.nanmean(E[:, 0]):+.3f} vs alone {np.nanmean(N[:, 0]):+.3f}"
                  f" | injury split (hurt - unhurt), gens>=1: {np.nanmean(I[:, 1:]):+.3f}")
        # F3
        e1 = np.array([gen_stat(r, "tend_rate", 0, 0.2) for r in A[core]]); l1 = np.array([gen_stat(r, "tend_rate", 0.8, 1.01) for r in A[core]])
        E1, L1 = np.nanmean(e1, 0), np.nanmean(l1, 0)
        f3 = bool(np.all(E1[1:] >= 0.3) and np.all(L1[1:] < 0.2 * E1[1:]))
        print(f"F3 weaning per generation: first fifth {np.round(E1, 3).tolist()} -> last fifth {np.round(L1, 3).tolist()} -> {V(f3)}{mtag}")
        # F4 / F5
        for a in (core, plain):
            if a not in A:
                continue
            pl, sl, pz, sz = paired(adapt(root, a, "poison_live"), adapt(root, a, "sham_live"),
                                    adapt(root, a, "poison_live_zlesion"), adapt(root, a, "sham_live_zlesion"))
            if len(pl):
                did = (pl - sl) - (pz - sz)
                dz = did.mean() / did.std(ddof=1) if len(did) > 1 and did.std(ddof=1) > 0 else float("nan")
                pre = paired(adapt(root, a, "poison_live", "pre"), adapt(root, a, "poison_live_zlesion", "pre"))
                fp, fs = paired(adapt(root, a, "poison_live", "food"), adapt(root, a, "sham_live", "food"))
                print(f"F4 {a:14s} sham-corrected lesion DiD {did.mean():+.4f} ± {did.std(ddof=1) if len(did) > 1 else 0:.4f}, dz {dz:+.2f}"
                      + (f" -> {V(dz > 0.8)}{tag}" if a == core else "  (reference: removes memory, not the body route)")
                      + f" | lesion cost before the switch {np.mean(pre[0] - pre[1]):+.4f} | food-stepping after poison, minus sham {np.nanmean(fp - fs):+.3f}")
        if plain in A:
            pf, sf = paired(adapt(root, core, "poison_frozen"), adapt(root, core, "sham_frozen"))
            qf, qs = paired(adapt(root, plain, "poison_frozen"), adapt(root, plain, "sham_frozen"))
            if len(pf) and len(qf):
                Cc, Pc = pf - sf, qf - qs; lo, hi = boot_ci(Cc, Pc)
                print(f"F5 frozen-weight adaptation (poison - sham): core {Cc.mean():+.4f} vs plain {Pc.mean():+.4f}, d {d(Cc, Pc):+.2f} "
                      f"(95% CI [{lo:+.4f}, {hi:+.4f}]) -> {V(d(Cc, Pc) > 0.8)}{tag}")
        # F6
        if reset in A:
            def per_contact(r):
                v = []
                for gl in r["logs"][1:]:
                    head = gl[:max(1, len(gl) // 3)]
                    nov = np.sum([x.get("novel_contacts", 0) for x in head]); con = np.sum([x.get("contacts", 0) for x in head])
                    v.append((nov / con if con else np.nan, nov / len(head), con / len(head)))
                return np.nanmean(np.array(v), 0)
            H = np.array([per_contact(r) for r in A[core]]); R = np.array([per_contact(r) for r in A[reset]])
            def b4(a):
                v = [json.load(open(f)).get("B4", {}).get("novel_first3") for f in sorted((Path(root) / a).glob("*_probes.json"))]
                v = [x for x in v if x is not None]; return float(np.mean(v)) if v else float("nan")
            bc, br = b4(core), b4(reset)
            agree = (np.sign(H[:, 0].mean() - R[:, 0].mean()) == np.sign(bc - br)) if bc == bc and br == br else False
            print(f"F6 (two-sided) novel hits per contact core {H[:, 0].mean():.3f} vs reset {R[:, 0].mean():.3f}, d {d(H[:, 0], R[:, 0]):+.2f}"
                  f" | raw {H[:, 1].mean():.1f} vs {R[:, 1].mean():.1f} | contacts {H[:, 2].mean():.1f} vs {R[:, 2].mean():.1f}"
                  f" | B4 novel_first3 {bc:.2f} vs {br:.2f} ({'agrees' if agree else 'DISAGREES: not scored'}){mtag}")
        # F8 descriptive
        if alone in A:
            auc = lambda rs: np.array([np.mean(r["curves"][-1]["perf"]) for r in rs])
            print(f"F8 what raising changes (core - alone, last generation, descriptive): level {L[core].mean() - L[alone].mean():+.4f}"
                  f" (CI [{boot_ci(L[core], L[alone])[0]:+.4f}, {boot_ci(L[core], L[alone])[1]:+.4f}]) | learning-curve AUC "
                  f"{auc(A[core]).mean() - auc(A[alone]).mean():+.4f}")
            try:
                import report_e42
                rc, ra = report_e42.affect_readouts(root, core), report_e42.affect_readouts(root, alone)
                print(f"   need R^2 in z {rc['need_r2']:+.3f} vs {ra['need_r2']:+.3f} | damage R^2 {rc['dmg_r2']:+.3f} vs {ra['dmg_r2']:+.3f}")
            except Exception as e:
                print(f"   (affect readouts unavailable: {e})")
    sys.exit(0 if gate else 3)


if __name__ == "__main__":
    main()
