"""Closed-form checks for the revised plan (seconds of CPU).
1. Recovery law with world heterogeneity (beta-binomial retries).
2. Power of a paired, evaluation-time lesion with common random numbers (CRN).
3. G1 per-type sample sizes (Wilson half-widths)."""
import numpy as np
from math import comb, sqrt
from scipy.special import betaln
from scipy.stats import norm

def event_success(p, rho, m):
    """P(event succeeds within m attempts) when per-world success pi ~ Beta with mean p and ICC rho."""
    if rho <= 0: return 1 - (1 - p)**m
    s = 1/rho - 1; a, b = p*s, (1 - p)*s
    return 1 - np.exp(betaln(a, b + m) - betaln(a, b))
def next_after(p, rho, f):
    s = 1/rho - 1; a, b = p*s, (1 - p)*s
    return a/(a + b + f)
print("1. recovery law with heterogeneity (n = 5 events)")
for p in (0.80, 0.85, 0.90):
    for rho in (0.0, 0.10, 0.36):
        row = [event_success(p, rho, m) for m in (1, 2, 3)]
        r1 = next_after(p, rho, 1) if rho > 0 else p
        print(f"  p={p:.2f} ICC={rho:.2f}: per-event S(m=1,2,3) = {row[0]:.3f} {row[1]:.3f} {row[2]:.3f}"
              f" | 5-event goal S^5 = {row[0]**5:.3f} {row[1]**5:.3f} {row[2]**5:.3f} | success of the retry after 1 failure = {r1:.3f}")

print("\n2. paired lesion power (8 seeds x 750 rollouts per arm; CRN correlation c between arms' episode outcomes)")
for p in (0.75, 0.90):
    for c in (0.0, 0.5, 0.8):
        var_ep = 2*p*(1 - p)*(1 - c)          # variance of a per-episode paired difference
        se = sqrt(var_ep/(8*750))
        print(f"  p={p:.2f} CRN corr={c:.1f}: SE of the mean difference = {100*se:.2f} pts (+ seed-by-lesion spread); "
              f"min detectable effect (alpha .05/5 Holm worst case, power .8) ~ {100*se*(norm.ppf(1-.01/2)+norm.ppf(.8)):.1f} pts")
# between-method comparison, independent training seeds: seed SD dominates
for sd in (3, 6, 10):
    se = sqrt(2*sd**2/8)
    print(f"  method vs method, 8 vs 8 seeds, seed SD {sd} pts: SE {se:.1f} pts; 95% CI half-width ~ {2.145*se:.1f} pts (t, 14 df)")

print("\n3. G1 per-type trials: Wilson 95% half-width")
for n in (100, 200, 400):
    for p in (0.80, 0.90):
        z = 1.96; c = (p + z*z/(2*n))/(1 + z*z/n); hw = z*sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
        print(f"  n={n} p={p:.2f}: [{c-hw:.3f}, {c+hw:.3f}]")
print("\n4. puzzle clock: 24 presses x 30-36 steps =", 24*30, "-", 24*36, "of 1000 steps; a wrong press costs ~2 presses to undo")
