"""Part 3: nested variance decomposition of the choice probe (world > kind > copy) and the choice ceilings."""
import os, sys
import numpy as np
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import choice, TASKS

def nested(Y):
    """Y (W, K, C). Unbiased nested-ANOVA variance components: worlds, kinds within worlds, copies within kinds."""
    W, K, C = Y.shape
    g = Y.mean(); mw = Y.mean((1, 2)); mk = Y.mean(2)
    ss_w = K * C * ((mw - g) ** 2).sum(); ss_k = C * ((mk - mw[:, None]) ** 2).sum(); ss_c = ((Y - mk[..., None]) ** 2).sum()
    ms_w, ms_k, ms_c = ss_w / (W - 1), ss_k / (W * (K - 1)), ss_c / (W * K * (C - 1))
    s_c = ms_c; s_k = max((ms_k - ms_c) / C, 0.0); s_w = max((ms_w - ms_k) / (K * C), 0.0)
    return s_w, s_k, s_c

def boot(f, Y, B=1000, seed=0):
    r = np.random.default_rng(seed); vals = [f(Y[r.integers(0, len(Y), len(Y))]) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5], axis=0)

def gains(Y):
    """random, oracle-of-kind (plug-in upper bound; leave-one-copy-out lower bound; 2/2 split), best of 16."""
    W, K, C = Y.shape
    rnd = Y.mean((1, 2))
    plug = Y.mean(2).max(1)
    loo = np.mean([Y[np.arange(W), np.argmax(np.delete(Y, c, 2).mean(2), 1), c] for c in range(C)], 0)
    split = np.mean([Y[:, :, list(b)].mean(2)[np.arange(W), np.argmax(Y[:, :, list(a)].mean(2), 1)]
                     for a, b in (((0, 1), (2, 3)), ((2, 3), (0, 1)))], 0)
    best = Y.reshape(W, -1).max(1)
    base = Y[:, :, 0].mean(1)          # the un-jittered copy of each recalled grip (v=0)
    return dict(random=rnd.mean(), plug=plug.mean(), loo=loo.mean(), split=split.mean(), best16=best.mean(), base_copy=base.mean())

def retry(Yb, m):
    """P(at least one of m distinct random candidates succeeds), unbiased under exchangeability: 1 - C(n-s,m)/C(n,m)."""
    n = Yb.shape[1]; s = Yb.sum(1)
    return np.mean([1 - comb(n - int(si), m) / comb(n, m) for si in s])

for task in TASKS:
    Y, L, D, R, H = choice(task)
    W = len(Y)
    s_w, s_k, s_c = nested(Y); tot = s_w + s_k + s_c
    ci = boot(lambda y: np.array(nested(y)) / sum(nested(y)), Y, B=400)
    g = gains(Y)
    print(f"\n{task}: {W} worlds x 4 kinds x 4 copies (5 lives)")
    print(f"  variance: total {tot:.4f}; worlds {s_w:.4f} ({s_w / tot:.0%} [{ci[0][0]:.0%},{ci[1][0]:.0%}]), kinds {s_k:.4f} ({s_k / tot:.0%} [{ci[0][1]:.0%},{ci[1][1]:.0%}]), copies {s_c:.4f} ({s_c / tot:.0%} [{ci[0][2]:.0%},{ci[1][2]:.0%}])")
    print(f"  within-world: kind share {s_k / (s_k + s_c):.0%}; SD kind {np.sqrt(s_k):.3f}, SD copy {np.sqrt(s_c):.3f}; normal-model oracle-of-kind gain 1.029*SDk = {1.0294 * np.sqrt(s_k):+.3f}")
    print(f"  mean frac success: random {g['random']:.3f}; un-jittered copy {g['base_copy']:.3f}; oracle-of-kind: LOO {g['loo']:.3f} ({g['loo'] - g['random']:+.3f}), split {g['split']:.3f} ({g['split'] - g['random']:+.3f}), plug-in {g['plug']:.3f} ({g['plug'] - g['random']:+.3f}); best of 16 {g['best16']:.3f} ({g['best16'] - g['random']:+.3f})")
    for thr in (0.9,) + ((0.4,) if task == "stacking2" else ()):
        Yb = (Y >= thr).astype(float)
        sb = nested(Yb); tb = sum(sb); gb = gains(Yb)
        p = Yb.mean(); pw = Yb.mean((1, 2))
        icc = max(pw.var(ddof=1) - p * (1 - p) / 16, 0) / (p * (1 - p))      # between-world share of Bernoulli variance
        icc_k = max(Yb.mean(2).reshape(-1).var(ddof=1) - p * (1 - p) / 4, 0) / (p * (1 - p))  # between (world,kind) cells
        print(f"  [y>={thr}] p {p:.3f}; variance shares worlds {sb[0] / tb:.0%}, kinds {sb[1] / tb:.0%}, copies {sb[2] / tb:.0%}; ICC(world) {icc:.3f}, ICC(world,kind) {icc_k:.3f}")
        print(f"     random {gb['random']:.3f}; oracle-of-kind LOO {gb['loo']:.3f} / plug-in {gb['plug']:.3f}; best of 16 {gb['best16']:.3f}")
        print("     m random retries (fresh candidate each, same initial world): " + ", ".join(f"m={m}: {retry(Yb.reshape(W, -1), m):.3f}" for m in (1, 2, 3, 4, 6, 8, 16)))
        print("     homogeneous 1-(1-p)^m:                                       " + ", ".join(f"m={m}: {1 - (1 - p) ** m:.3f}" for m in (1, 2, 3, 4, 6, 8, 16)))
        # oracle kind + retries within it (copies of the best kind by LOO): P(at least one of m copies of the chosen kind)
        if thr == 0.9:
            frac_zero = np.mean(pw == 0); frac_one = np.mean(pw == 1)
            print(f"     worlds where no candidate finishes {frac_zero:.2f}; where all 16 do {frac_one:.2f}; where no copy of the best kind finishes: {np.mean(Yb.mean(2).max(1) == 0):.2f}")
    # within-kind spread of the jitter actually applied (log-squeeze, log-pace, height)
    lnD = np.log(D); lnR = np.log(R)
    print(f"  copy jitter within a kind: SD ln(squeeze) {lnD.std(2, ddof=1).mean():.3f}, SD ln(pace) {lnR.std(2, ddof=1).mean():.3f}, SD height frac {H.std(2, ddof=1).mean():.3f}; between kinds (kind means) SD ln(squeeze) {lnD.mean(2).std(1, ddof=1).mean():.3f}, height {H.mean(2).std(1, ddof=1).mean():.3f}")
    # per life
    per = []
    for l in range(5):
        y = Y[L == l]; sw, sk, sc = nested(y); gg = gains(y)
        per.append(f"life{l}: n{len(y)} kind/(kind+copy) {sk / (sk + sc):.0%} LOO gain {gg['loo'] - gg['random']:+.3f} best16 {gg['best16'] - gg['random']:+.3f}")
    print("  " + " | ".join(per))
