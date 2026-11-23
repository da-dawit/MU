"""Checks MU_IMAGINE_HAND's switch (OBS 5.283; cw_think.Thinker.imagine_hand), in seconds, without the simulator:
  python scripts/check_cw_imaginehand.py
a. by default imagination imagines with the body's hand, as before;
b. given an imagination hand, think() imagines with it, and the body (act) still corrects with its own.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_think as TK                                       # noqa: E402

seen = []
real_imagine = TK.imagine
TK.imagine = lambda wm, hand, *x, **k: (seen.append(("imagine", hand)), real_imagine(wm, hand, *x, **k))[1]


class Hand(torch.nn.Module):
    def __init__(self, name):
        super().__init__(); self.name = name

    def forward(self, mov, fix, tips, cmd):
        seen.append(("body" if self.name == "body" else "other", self.name))
        return torch.zeros(1, *tips.shape)


class WM(torch.nn.Module):
    K = 1

    def forward(self, mov, fix, tips, cmd):
        return torch.zeros(1, *mov.shape[:-1], 12)


def world():
    blk = np.zeros((1, 1, 16), np.float32); blk[0, 0, 0:3] = 0.065; blk[0, 0, 3:6] = (0.0, 0.0, 0.0325); blk[0, 0, 9] = 1.0
    goal = np.zeros((1, 1, 16), np.float32); goal[0, 0, 0:3] = 0.065; goal[0, 0, 3:6] = (0.0, 0.05, 0.15); goal[0, 0, 9] = 1.0
    tips = np.array([[[0.1, 0.0, 0.1], [-0.1, 0.0, 0.1], [0.0, 0.1, 0.10]]], np.float32)
    return dict(movable=blk, fixed=np.zeros((1, 0, 16), np.float32), goal=goal, tips=tips)


def run(with_ih):
    seen.clear()
    mem = TK.Memory(); mem.write(TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3),
                                            touching=np.array([True, True, False]), depth=0.01, rate=0.005,
                                            size=np.full(3, 0.065), rise=0.1, held=60))
    body = Hand("body"); mind = TK.Thinker(WM(), body, mem, 1, imagine_on=True, H=3)
    if with_ih:
        mind.imagine_hand = Hand("imagination")
    ob = world(); mind.reset(ob); mind.act(ob)
    return [h.name if hasattr(h, "name") else h for k, h in seen if k == "imagine"], [n for k, n in seen if k != "imagine"]


ok = True
im, calls = run(False)
a_ok = im and all(n == "body" for n in im) and "body" in calls
print(f"a. by default imagination uses the body's hand ({im[:1]}): {a_ok}"); ok &= bool(a_ok)
im, calls = run(True)
b_ok = im and all(n == "imagination" for n in im) and "imagination" in calls and "body" in calls
print(f"b. given one, imagination uses it ({im[:1]}), and the body still corrects with its own: {b_ok}"); ok &= bool(b_ok)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
