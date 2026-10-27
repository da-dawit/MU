"""Checks for the ratchet of culture (mw_parent.RATCHET, OBS 5.217), in seconds, on a synthetic lineage:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_ratchet.py
A grown mind's good story and its felt instances (one good, one bad) pass down four generations. Without the ratchet
each generation discounts them again (0.8, 0.64, 0.51); with it, every generation receives them at the child's trust.
"""
import importlib, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                          # noqa: E402
from step1.external import mu_story as MS                                   # noqa: E402
from step1.external.mu_gut import Gut                                       # noqa: E402
from step1.external.mu_probe import SceneGraph                              # noqa: E402


def lineage(ratchet):
    os.environ["MU_RATCHET"] = "1" if ratchet else "0"
    import step1.external.mw_parent as P
    P = importlib.reload(P)
    mem, gut = MS.StoryMemory(), Gut(bandwidth=0.5)
    st = MS.Story(SceneGraph(1), roles={"target": 0}, sentence=[("grasp", "target")], valence=1.0, source="pick-place-v3 world 0")
    st.info = dict(verb="grasp", way=np.zeros(3)); mem.write(st)
    gut.write(np.zeros(4), 1.0, 1.0); gut.write(np.ones(4), -1.0, 5.0)              # a liking, and a fear (MARK)
    out = []
    for gen in range(2, 5):                                                          # G2, G3, G4
        cm, cg = MS.StoryMemory(), Gut(bandwidth=0.5)
        par = P.MWParent(mem, gut)
        par.show(cm, "pick-place-v3"); par.refer(cg, np.stack([np.zeros(4), np.ones(4)]))
        out.append((gen, round(cm.stories[0].strength, 3), [round(w, 3) for w in cg.w]))
        mem, gut = cm, cg
    return out

for r in (False, True):
    res = lineage(r)
    print(f"ratchet {'on ' if r else 'off'}: " + "; ".join(f"G{g}: story {s}, felt weights {w}" for g, s, w in res))
    if r:
        assert all(s == 0.8 and w == [0.8, 4.0] for _, s, w in res)
    else:
        assert res[-1][1] == round(0.8 ** 3, 3)
print("all checks passed")
