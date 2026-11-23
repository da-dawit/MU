"""Revised lead Monte Carlo for MU-F on OGBench cubes (2026-11-23, after red-team review).

Changes from lead/mc_merged.py (each one answers a review objection):
  * fair lesion arms: abort by a threshold on the SAME forecast (delay U(15,50)) instead of a
    timeout; retry by tabu instead of copying the failed choice; gut lesion = plain argmax of the
    same forecast (best-of-N re-ranking stays); fear lesion = damage term set to 0 in planning.
  * a share `vis` of failures is visible in the state at once (drop, misplacement): every detector
    catches them in ~3 steps; only stall-type failures pay the detector's delay.
  * recovery priors are broad and data-free until the week-1 drop test (R0) measures them:
    kappa (retry quality) U(.2,.8), unrecoverable c U(.05,.25), world ICC rho_w U(.15,.4).
  * harder rare events: per-level stack decrement d_s U(.03,.15), clutter d_o U(.05,.35).
  * conditions: 'uncond'; 'G1' = every event type's first-try success >= .80 and table >= .88
    (rejection sampling); 'G1+R0' = G1 and drop test passed (kappa >= .5, c <= .15).
  * one perturbation protocol: one finished relation undone at a random time in [0.15H, 0.5H].
Move codes: t table move, uK lift from a K-high stack, sK place at level K, o cluttered grasp.
The task structures encode the PUBLIC official goals (disclosed; the lockbox is the generated suite)."""
import numpy as np, time
rng = np.random.default_rng(11)
TASKS = {
 "double":    ([["t"], ["t","t"], ["t","t"], ["t","t","t"], ["t","s1"]], 500),
 "triple":    ([["t"], ["t"]*3, ["u2","u1","t"], ["t"]*4, ["t","s1","s2"]], 1000),
 "quadruple": ([["t"]*2, ["t"]*4, ["o","u1","o","t"], ["t"]*5, ["t","s1","s2","s3"]], 1000),
 "octuple":   ([["t"]*4, ["o"]*8, ["o","t"]*4, ["o"]*8, ["u1","t"]*2+["t","s1"]*2], 1500),
}
U = lambda a, b: rng.uniform(a, b)
def type_p(m, h, env="quadruple"):
    lvl = int(m[1:]) if m[0] in "su" else 0
    p = h["p_t"] - h["d_s"]*lvl*(m[0] == "s") - 0.5*h["d_s"]*lvl*(m[0] == "u") - h["d_o"]*(m == "o")
    if env == "octuple": p -= h["d_z"]
    return p
def draw(cond):
    while True:
        h = dict(p_t=U(.70, .97), d_s=U(.03, .15), d_o=U(.05, .35), d_z=U(.05, .25),
                 kap=U(.2, .8), c=U(.05, .25), rho_w=U(.15, .40), vis=U(.4, .8),
                 D_c=U(10, 40), a_c=U(.01, .04),          # forecast-based change detector (full)
                 D_th=U(15, 50), f_th=U(.01, .05),        # threshold on the same forecast (fair control)
                 g_m=U(0, .15),                           # marker advantage over tabu on retry quality (guess)
                 d_g=U(0, .04), d_c=U(0, .015),           # basin smoothing over plain argmax (guess)
                 u_f=U(.03, .10), m_u=U(1.2, 2.0),        # damage per failure; x m_u without the damage term
                 mu_s=U(85, 130), tf=U(30, 90))
        if cond == "uncond": h["p_t"] = U(.70, .95); return h
        ok = h["p_t"] >= .88 and all(type_p(m, h) >= .80 for m in ("s3", "u3", "o"))
        if not ok: continue
        if cond == "G1+R0": h["kap"] = U(.5, .8); h["c"] = U(.05, .15)
        return h
ARMS = {
 "full": {},
 "-emotion(fair)": dict(det="th", tabu=True, gut=False, dmg=False),
 "-frustration(fair)": dict(det="th"),
 "-markers(tabu)": dict(tabu=True),
 "-gut(plain argmax)": dict(gut=False),
 "-fear(d=0)": dict(dmg=False),
 "no-replan control": dict(det="th", tabu=True, gut=False, dmg=False, replan=False),
}
def sim(env, task, h, arm, n=1200, perturb=False, dp=0.0):
    moves, H = TASKS[env][0][task], TASKS[env][1]
    K = len(moves); s = 1/h["rho_w"] - 1
    P = np.array([type_p(m, h, env) - dp for m in moves])
    if arm.get("gut", True):
        P = P + np.array([h["d_g"]*(m == "o" or m[0] in "su") + h["d_c"] for m in moves])
    P = np.clip(P, .02, .99)
    pi = rng.beta(P*s, (1-P)*s, size=(n, K))
    t = np.zeros(n); pos = np.zeros(n, int); alive = np.ones(n, bool); failed = np.zeros(n, bool)
    D, fa = (h["D_th"], h["f_th"]) if arm.get("det") == "th" else (h["D_c"], h["a_c"])
    kap = h["kap"]*(1 - h["g_m"]) if arm.get("tabu") else h["kap"]
    u = h["u_f"]*(h["m_u"] if arm.get("dmg", True) is False else 1)
    Tp = rng.uniform(.15*H, .5*H, n); hit = np.zeros(n, bool)
    for _ in range(80):
        if perturb:
            go = alive & ~hit & (t >= Tp)
            if go.any():
                hit |= go; w = go & (pos > 0)
                if not arm.get("replan", True): alive[w] = False
                pos[w] -= 1
        act = alive & (pos < K)
        if not act.any(): break
        idx = np.arange(n)[act]; pcur = pi[idx, pos[idx]]
        q = np.where(failed[idx], kap*pcur, pcur)*(1 - fa)
        ok = rng.random(idx.size) < q
        si, fi = idx[ok], idx[~ok]
        t[si] += np.maximum(50, rng.normal(h["mu_s"], 20, si.size)); pos[si] += 1; failed[si] = False
        vis = rng.random(fi.size) < h["vis"]
        t[fi] += rng.uniform(h["tf"]*.5, h["tf"]*1.5, fi.size) + np.where(vis, 3.0, D)
        if not arm.get("replan", True):
            alive[fi[rng.random(fi.size) < .5]] = False
        alive[fi[rng.random(fi.size) < h["c"]]] = False
        dmg = (rng.random(fi.size) < u) & (pos[fi] > 0); pos[fi[dmg]] -= 1
        failed[fi] = True
        alive &= t <= H
    return float(np.mean(alive & (pos >= K)))
def q(x): x = np.asarray(x)*100; return f"{np.median(x):5.1f} [{np.quantile(x,.1):5.1f},{np.quantile(x,.9):5.1f}]"
def run(cond, envs, arms, ndraw, **kw):
    out = {e: {a: [] for a in arms} for e in envs}
    for _ in range(ndraw):
        h = draw(cond)
        for e in envs:
            for a in arms:
                out[e][a].append(np.mean([sim(e, k, h, ARMS[a], **kw) for k in range(5)]))
    return {e: {a: np.array(v) for a, v in d.items()} for e, d in out.items()}
if __name__ == "__main__":
    t0 = time.time()
    ENVS = ("double", "triple", "quadruple", "octuple")
    for cond in ("uncond", "G1", "G1+R0"):
        r = run(cond, ENVS, list(ARMS), 70)
        print(f"\n=== condition {cond} ===")
        for e in ENVS:
            f = r[e]["full"]
            line = f"{e:9s} full {q(f)}"
            if e == "quadruple": line += f"  P>=70 {np.mean(f>=.70):.2f} P>=82 {np.mean(f>=.82):.2f} P>=88 {np.mean(f>=.88):.2f} P>=90 {np.mean(f>=.90):.2f}"
            if e == "triple": line += f"  P>=75 {np.mean(f>=.75):.2f} P>=85 {np.mean(f>=.85):.2f}"
            if e == "double": line += f"  P>=85 {np.mean(f>=.85):.2f}"
            if e == "octuple": line += f"  P>=34 {np.mean(f>=.34):.2f} P>=25 {np.mean(f>=.25):.2f}"
            print(line)
            for a in ARMS:
                if a != "full": print(f"     {a:22s} {q(r[e][a]-f)}")
    # perturbation protocol (G1+R0), quadruple and triple
    print("\n=== perturbation: one finished relation undone at U(.15H,.5H); condition G1+R0 ===")
    for e in ("triple", "quadruple"):
        base = run("G1+R0", (e,), ["full", "no-replan control", "-emotion(fair)"], 50)
        pert = run("G1+R0", (e,), ["full", "no-replan control", "-emotion(fair)"], 50, perturb=True)
        f0, f1 = base[e]["full"], pert[e]["full"]
        print(f"{e:9s} full {q(f0)} -> perturbed {q(f1)}  retention {np.median(f1/np.maximum(f0,1e-9)):.2f}"
              f" | no-replan {q(base[e]['no-replan control'])} -> {q(pert[e]['no-replan control'])}"
              f" | emotion lesion unperturbed {q(base[e]['-emotion(fair)']-f0)} perturbed {q(pert[e]['-emotion(fair)']-f1)}")
    # dose-response: emotion's fair lesion vs first-try success (more failures -> larger cost?)
    print("\n=== dose-response (G1+R0, quadruple): every event's first-try p lowered by dp ===")
    for dp in (0.0, 0.05, 0.10, 0.15):
        r = run("G1+R0", ("quadruple",), ["full", "-emotion(fair)"], 50, dp=dp)
        f = r["quadruple"]["full"]
        print(f"dp={dp:.2f}  full {q(f)}  -emotion(fair) {q(r['quadruple']['-emotion(fair)']-f)}")
    print(f"\ncpu s {time.time()-t0:.1f}")
