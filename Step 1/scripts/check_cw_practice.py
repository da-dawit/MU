"""Checks the practice of OBS 5.265 (cw_practice5; cw_think.Episode.valence), in seconds, without the simulator:
  python scripts/check_cw_practice.py
a. a lift felt in play is valued exactly as before; a practised try half by how it lifted, half by how far it carried
   its task; an episode saved before practice existed (no carry field) still reads as before;
b. the next round: a world that fell short is tried again (the same seed), up to the retries, with frustration's
   temperature rising 0.25 a retry; a world done, or tried enough, gets a fresh seed and a cool temperature;
c. a written try keeps the grip it ended with, what it did, how far it carried, and is written more strongly the more it
   surprised imagination (at most 2);
d. recalled for a block like it, a grip that carried comes before one that only lifted.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK      # noqa: E402
import cw_practice5 as PR                       # noqa: E402


def ep(rise, held, carry=-1.0, depth=0.016):
    return TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), touching=np.array([True, True, False]),
                      depth=depth, rate=0.004, size=np.full(3, 0.065), rise=rise, held=held, carry=carry)


ok = True
play = ep(0.10, 60); old = ep(0.05, 30); del old.__dict__["carry"]
a_ok = (abs(play.valence() - 1.0) < 1e-12 and abs(ep(0.05, 30).valence() - 0.5) < 1e-12 and abs(old.valence() - 0.5) < 1e-12
        and abs(ep(0.10, 60, carry=0.2).valence() - 0.6) < 1e-12 and abs(ep(0.05, 30, carry=1.0).valence() - 0.75) < 1e-12)
print(f"a. play's lifts valued as before; a practised try half lift, half carry; an older saved episode reads as before: {a_ok}")
ok &= a_ok
fresh = iter(range(100, 200))
s, n, t, temp = PR.next_worlds([1, 2, 3, 4], ["P10", "P10d", "P10", "P10d"], [0.3, 0.95, 0.5, 0.1], [0, 0, 2, 3], fresh, 3)
b_ok = s == [1, 100, 3, 101] and t == [1, 0, 3, 0] and temp == [0.25, 0.0, 0.75, 0.0] and n == ["P10", "P10d", "P10", "P10d"]
print(f"b. short worlds retried with rising temperature, done or tried-enough ones fresh: seeds {s}, tries {t}, temps {temp}: {b_ok}")
ok &= b_ok
f = {k: torch.zeros(2, 3) if k in ("face", "lat", "hfrac", "goal", "use") else torch.zeros(2) for k in TK.Plan.__dataclass_fields__}
f["face"] = torch.tensor([[0, 2, -1], [1, 3, -1]]); f["use"] = torch.tensor([[True, True, False], [True, True, False]])
f["lat"] = torch.full((2, 3), 0.1); f["hfrac"] = torch.full((2, 3), 0.3); f["depth"] = torch.tensor([0.017, 0.021]); f["rate"] = torch.full((2,), 0.004)
plan = TK.Plan(**f)
e1 = PR.practised_episode(plan, 1, np.full(3, 0.065), 0.12, 80, 0.4, expected=0.02, real=0.12, source="x")
e2 = PR.practised_episode(plan, 0, np.full(3, 0.065), 0.12, 80, 0.9, expected=0.02, real=0.70, source="y")
c_ok = (list(e1.face) == [1, 3, -1] and abs(e1.depth - 0.021) < 1e-6 and e1.carry == 0.4 and e1.held == 80
        and list(e1.touching) == [True, True, False] and abs(e1.strength - 2.0) < 1e-9 and abs(e2.strength - 2.0) < 1e-9
        and abs(PR.practised_episode(plan, 0, np.full(3, 0.065), 0.1, 60, 1.0, 0.03, 0.035, "z").strength - 1.05) < 1e-9)
print(f"c. a written try keeps its grip, what it did and how far it carried; surprise writes it more strongly (at most 2): {c_ok}")
ok &= c_ok
m = TK.Memory(); m.write(ep(0.12, 80, carry=0.1, depth=0.024)); m.write(ep(0.12, 80, carry=0.95, depth=0.015))
top = m.recall(np.full(3, 0.065), k=1)[0]
d_ok = abs(top.carry - 0.95) < 1e-12 and abs(top.depth - 0.015) < 1e-12
print(f"d. recalled for a block like it, the grip that carried (squeeze {100 * top.depth:.1f} cm) comes first: {d_ok}"); ok &= d_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
