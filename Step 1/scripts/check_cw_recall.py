"""Checks MU_RECALL_TASK (OBS 5.275; cw_think.Episode.practised_in, Memory.recall), in seconds, without the simulator:
  python scripts/check_cw_recall.py
a. sources read: 'practice picking P10 seed 8000001 try 0' was practised in picking; a play lift ('results/.../pushing.npz')
   and an episode with no source were practised in no task;
b. off (the default): recall is as before, every episode in every task (a practised picking try comes up for pushing);
c. on, in pushing: a try practised in picking is not recalled; pushing's practised tries and every play lift still are,
   in the same order as before among them;
d. on, with no task given (a mind that does not know its task): as before.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_RECALL_TASK"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def ep(TK, source, valence_rise, strength=1.0, carry=-1.0):
    return TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), touching=np.array([True, True, False]),
                      depth=0.012, rate=0.004, size=np.full(3, 0.065), rise=valence_rise, held=60, strength=strength,
                      source=source, carry=carry)


def memory(TK):
    m = TK.Memory()
    m.write(ep(TK, "practice picking P10 seed 8000001 try 0", 0.10, strength=2.0, carry=0.9))   # strongest
    m.write(ep(TK, "results/cw_objects5/play2/pushing.npz", 0.10))
    m.write(ep(TK, "practice pushing P10d seed 8001000 try 1", 0.05, strength=1.5, carry=0.8))
    m.write(ep(TK, "", 0.04))
    return m


ok = True
TK = think(False)
e = memory(TK).episodes
a_ok = e[0].practised_in() == "picking" and e[1].practised_in() is None and e[2].practised_in() == "pushing" and e[3].practised_in() is None
print(f"a. practised in: {[x.practised_in() for x in e]}: {a_ok}"); ok &= a_ok
size = np.full(3, 0.065)
off = [x.source for x in memory(TK).recall(size, k=4, task="pushing")]
b_ok = TK.RECALL_TASK is False and off[0].startswith("practice picking")
print(f"b. off: in pushing, the first recalled is a picking try ({off[0][:24]}): {b_ok}"); ok &= b_ok
TK = think(True); on_flag = TK.RECALL_TASK
on = [x.source for x in memory(TK).recall(size, k=4, task="pushing")]
c_ok = on_flag is True and not any(s.startswith("practice picking") for s in on) and on == [s for s in off if not s.startswith("practice picking")]
print(f"c. on, in pushing: {on}: {c_ok}"); ok &= c_ok
none = [x.source for x in memory(TK).recall(size, k=4)]
d_ok = none == off
print(f"d. on, no task given: as before: {d_ok}"); ok &= d_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
