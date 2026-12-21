"""Scenario mixture over the week-1/2 gates, using mc_revised.sim unchanged (full arm only).
G1 = every event type's first-try success >= .80 (table >= .88); R0 = drop test passed (kappa >= .5, c <= .15).
Subjective gate probabilities (stated, not computed): P(G1 & R0) = .30, P(G1 & not R0) = .15, P(not G1) = .55."""
import numpy as np, mc_revised as M
rng = M.rng
def draw_mix(kind):
    if kind == "G1&R0": return M.draw("G1+R0")
    if kind == "G1&~R0":
        h = M.draw("G1"); h["kap"] = rng.uniform(.2, .5); h["c"] = rng.uniform(.15, .25); return h
    while True:                      # not G1: some type below .80 but table moves still >= .70
        h = M.draw("uncond")
        if not (h["p_t"] >= .88 and all(M.type_p(m, h) >= .80 for m in ("s3", "u3", "o"))): return h
W = {"G1&R0": .30, "G1&~R0": .15, "~G1": .55}
res = {k: {e: [] for e in ("double", "triple", "quadruple", "octuple")} for k in W}
for k in W:
    for _ in range(60):
        h = draw_mix(k)
        for e in res[k]:
            res[k][e].append(np.mean([M.sim(e, t, h, M.ARMS["full"], n=800) for t in range(5)]))
for k in W:
    print(k, "  ".join(f"{e} {M.q(np.array(v))}" for e, v in res[k].items()))
print("\nmixture (weights", W, ")")
for e, bars in (("double", (85,)), ("triple", (75, 85)), ("quadruple", (75, 82, 88, 90)), ("octuple", (25, 34))):
    samples = np.concatenate([np.random.default_rng(0).choice(np.array(res[k][e]), size=int(W[k]*6000)) for k in W])
    print(f"{e:9s} median {np.median(samples)*100:5.1f} [10%,90%] [{np.quantile(samples,.1)*100:5.1f},{np.quantile(samples,.9)*100:5.1f}] "
          + " ".join(f"P>={b}: {np.mean(samples>=b/100):.2f}" for b in bars))
