"""Learning efficiency on MU-Bench (OBS 5.54): every agent meets the SAME stream of objects (3,000, drawn from the known
families including the look-alike jars) and learns as it goes — the RL agents by gradient training, MU and the rules by
living. Per object: score = success - 0.05 attempts - 0.03 hefts.

  python "Step 1/scripts/report_auc.py" ["Step 1/results/v22_remote/v22/mubench"]

Reported per agent (mean over seeds, bootstrap 95% CI):
  AUC@n        mean score over the first n objects (n = 100, 300, 1000, 3000): the normalised area under the learning curve
  breaks       objects broken over the whole stream (irreversible mistakes made while learning)
  competence   the first n >= 100 at which the mean score of objects n-99..n reaches 0.85 (90% of the oracle's 0.95);
               never -> 3001
Predictions A1-A4, fixed BEFORE any result existed (2026-10-02, written with the v2.2 batch):
  A1  AUC@300: MU-2 v2.2 - each of PPO, TD3, RL², VariBAD, PG-bandit: paired 95% CI lower bound > 0.
  A2  AUC@3000: MU-2 v2.2 - PPO and MU-2 v2.2 - TD3: paired 95% CI lower bounds > 0.
  A3  breaks over the stream: MU-2 v2.2 - each of PPO, TD3, RL², VariBAD: paired 95% CI upper bound < 0.
  A4  competence: MU-2 v2.2's median over seeds is below one tenth of PPO's median and below one tenth of TD3's.
"""
import glob, json, sys
import numpy as np

NS = (100, 300, 1000, 3000)
MU = "mu2v22"
RL = ("ppo", "td3", "rl2", "varibad", "pg")


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def competence(score, thr=0.85, w=100):
    sc = np.asarray(score, float)
    if len(sc) < w:
        return len(sc) + 1
    roll = np.convolve(sc, np.ones(w) / w, mode="valid")          # roll[i] = mean of objects i..i+w-1
    hit = np.nonzero(roll >= thr)[0]
    return int(hit[0] + w) if len(hit) else len(sc) + 1


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            if all("online" in x for x in lst):
                runs.setdefault(a, []).extend(lst)
    return runs


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/v22_remote/v22/mubench"
    runs = load(root)
    if not runs:
        print("no online (AUC) results"); return
    N = min(len(x["online"]["score"]) for lst in runs.values() for x in lst)
    ns = [n for n in NS if n <= N]
    print(f"=== learning efficiency: the same {N}-object stream for every agent; seeds per agent "
          f"{ {a: len(v) for a, v in runs.items()} } ===")
    print(f"{'agent':10s} " + " ".join(f"{'AUC@' + str(n):>18s}" for n in ns) + f" {'breaks':>16s} {'competence (median)':>20s}")
    stats = {}
    for a, lst in sorted(runs.items(), key=lambda kv: -np.mean([np.mean(x["online"]["score"][:N]) for x in kv[1]])):
        auc = {n: [float(np.mean(x["online"]["score"][:n])) for x in lst] for n in ns}
        br = [int(np.sum(x["online"]["broke"][:N])) for x in lst]
        comp = [competence(x["online"]["score"][:N]) for x in lst]
        stats[a] = dict(auc=auc, br=br, comp=comp)
        cells = []
        for n in ns:
            m, lo, hi = ci(auc[n]); cells.append(f"{m:.3f} [{lo:.2f},{hi:.2f}]")
        m, lo, hi = ci(br)
        print(f"{a:10s} " + " ".join(f"{c:>18s}" for c in cells) + f" {m:6.1f} [{lo:4.0f},{hi:4.0f}] {np.median(comp):>14.0f}"
              + (" (some never)" if max(comp) > N else ""))
    if MU not in stats:
        return
    pair = lambda a, b, key, n=None: [x - y for x, y in zip(stats[a][key][n] if n else stats[a][key],
                                                           stats[b][key][n] if n else stats[b][key])]
    print()
    if 300 in ns:
        oks, parts = [], []
        for b in RL:
            if b in stats:
                m, lo, hi = ci(pair(MU, b, "auc", 300)); oks.append(lo > 0); parts.append(f"{b} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        print("A1  AUC@300, MU-2 v2.2 minus: " + "; ".join(parts) + f"  -> {'PASS' if oks and all(oks) else 'FAIL'}")
    if 3000 in ns:
        oks, parts = [], []
        for b in ("ppo", "td3"):
            if b in stats:
                m, lo, hi = ci(pair(MU, b, "auc", 3000)); oks.append(lo > 0); parts.append(f"{b} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        print("A2  AUC@3000, MU-2 v2.2 minus: " + "; ".join(parts) + f"  -> {'PASS' if oks and all(oks) else 'FAIL'}")
    oks, parts = [], []
    for b in ("ppo", "td3", "rl2", "varibad"):
        if b in stats:
            m, lo, hi = ci(pair(MU, b, "br")); oks.append(hi < 0); parts.append(f"{b} {m:+.1f} [{lo:+.1f},{hi:+.1f}]")
    print("A3  breaks over the stream, MU-2 v2.2 minus: " + "; ".join(parts) + f"  -> {'PASS' if oks and all(oks) else 'FAIL'}")
    if "ppo" in stats and "td3" in stats:
        mu, p, t = (float(np.median(stats[a]["comp"])) for a in (MU, "ppo", "td3"))
        print(f"A4  competence medians: MU-2 v2.2 {mu:.0f}, PPO {p:.0f}, TD3 {t:.0f} (never = {N + 1})  -> "
              f"{'PASS' if mu < p / 10 and mu < t / 10 else 'FAIL'}")


if __name__ == "__main__":
    main()
