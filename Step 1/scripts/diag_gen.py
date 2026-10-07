"""Why do children raised by a grown MU break glass jars after the parent leaves? Replays seed 90 (gen 0 alone, then gen 1
raised by the grown MU / by the oracle / alone) with full trails, and prints every break after object 300."""
import sys, collections, numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from run_mubench import make, run_stream
from step1.mubench.env import MUBenchEnv, FAMILIES_V2 as FAM, sample_object
from step1.mubench.mu2_v2 import GrownParent, OracleParent
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 90
def stream(g):
    grng = np.random.default_rng(50_000 + 97 * seed + g)
    return [sample_object(FAM[i], grng) for i in grng.integers(0, len(FAM), 1000)]
e0 = MUBenchEnv(1000 * seed); a0 = make("mu2eg", e0, 1000 * seed); a0.parent = False
r0 = run_stream(a0, e0, stream(0), 4)
print("gen0 breaks", sum(r["broke"] for r in r0), flush=True)
for arm in ("watch", "oracle", "alone"):
    env = MUBenchEnv(1000 * seed + 1); c = make("mu2eg", env, 1000 * seed + 1)
    p = GrownParent(a0, seed=7 * seed + 1) if arm == "watch" else (OracleParent(env) if arm == "oracle" else None)
    if p is None: c.parent = False
    rows = run_stream(c, env, stream(1), 4, parent=p, warn=p is not None, leave=300)
    print(f"\n===== {arm}: childhood breaks {sum(r['broke'] for r in rows[:300])}, after {sum(r['broke'] for r in rows[300:])}; "
          f"pop_b {np.round(c.pop_b, 2).tolist()} fear {c.fear:.3f} trust {c.trust():.2f}", flush=True)
    fams = collections.Counter(r["family"] for r in rows[:300])
    warned = collections.Counter(r["family"] for r in rows[:300] if r.get("warns", 0))
    print("  childhood: met", dict(fams), "| warned on", dict(warned))
    told = collections.Counter((r["family"], t["out"], t.get("advice")) for r in rows[:300] for t in r["trail"] if t["kind"] in ("warn", "call"))
    print("  childhood advice (family, act, F):", dict(told.most_common(12)))
    for i, r in enumerate(rows):
        if r["broke"] and i >= 300:
            print(f"  BREAK at {i} {r['family']} mass {r['mass']:.3f} bf {r['break_force']:.1f}: " +
                  " ".join(f"{t['kind'][0]}{'' if t['F'] is None else int(t['F'])}->{t['out']}({t['pred']})" for t in r["trail"]))
    jars = [r for r in rows[300:] if r["family"] in ("jar_glass", "can_empty")]
    print(f"  after leaving, glass jars + empty cans: n {len(jars)}, hefted {np.mean([r['probes'] > 0 for r in jars]):.2f}, "
          f"first grip mean {np.mean([next((t['F'] for t in r['trail'] if t['kind'] == 'grasp'), 0) for r in jars]):.1f} N")
