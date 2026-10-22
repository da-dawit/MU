"""What "done" feels like: a concept grounded in feeling, named by the parent while the child practises (IDEA.md: words
grounded in feeling; OBS 5.180). MU is Dawit Chun's idea.

  done = Done()
  done.teach(x, met)          # in practice: the parent says "done!" (met) or nothing, at a felt moment x
  done.settle()               # after practice: what was named becomes felt instances
  done.feels(x)               # alone, at test time: does this moment feel like "done"?
  done.p(x)                   # ... and how much: the brake on the MU jump (mw_jump: maybe it is done already)
  x = Done.moment(R, best, felt_success, still, at_thing, on_path, trend)

In the meta-test's adaptation episodes MU often succeeded without knowing it: on ten never-played tasks, 29 of the 45
goals whose reward never felt like success had met Meta-World's success in adaptation (OBS 5.180). What success
feels like was one number learned in practice (`felt_success`, the reward of a task done well), and a button pressed
home or a handle pulled up is done at a lower reward. A child learns what "done" is from someone who knows: the parent
says so when it happens, and the child keeps how that moment felt.

**The felt moment** (task-general, all felt, nothing about the task):
- how good the reward is against what success has felt like (`felt_success`), and against the best this task has
  given so far;
- whether the thing MU acts on has stopped, whether the hand is at it, whether it moves only along a path (a button,
  a handle, a door: things are done when they reach their stop);
- whether the reward is still rising.

**Named, then felt.** Each named moment and each unnamed one near it in feel is a felt instance (+1 done, -1 not), as
in the gut (mu_gut.Gut): a new moment feels like "done" as far as the instances near it say so, and only when enough
of them lie near (an unfamiliar feeling is not believed). The parent names in practice only; at test time MU is alone.
"""
from __future__ import annotations

import numpy as np

from step1.external.mu_gut import Gut

BANDWIDTH = 0.25      # felt moments this far apart (in the scaled features) feel alike
SURE = 0.7            # a moment feels like "done" when this share of the instances near it were named so
MASS = 2.0            # ... and at least this much named experience lies near
KEEP = 160            # named moments kept per practised task (and as many unnamed ones, the nearest misses first)


class Done:
    def __init__(self):
        self.gut = Gut(bandwidth=BANDWIDTH, cap=40000)
        self.pos, self.neg = [], []                    # this task's moments while it is practised

    @staticmethod
    def moment(R, best, felt_success, still, at_thing, on_path, trend):
        """The felt moment (6,): reward against success and against the task's best, still, hand at the thing, on a
        path, still rising."""
        fs = max(float(felt_success or 10.0), 1e-6)
        return np.array([np.clip(R / fs, -0.2, 1.2), np.clip(R / max(best, 1e-6), -0.2, 1.2), float(still),
                         float(at_thing), float(on_path), np.clip(trend / fs * 5.0, -1.0, 1.0)])

    def teach(self, x, met):
        (self.pos if met else self.neg).append(np.asarray(x, float))

    def settle(self, rng=None):
        """The task's named moments become felt instances: those named "done", and as many not named, the nearest
        misses first (high reward, not done: where the line is)."""
        rng = rng or np.random.default_rng(0)
        pos, neg = self.pos, self.neg
        if pos:
            idx = rng.choice(len(pos), min(KEEP, len(pos)), replace=False)
            for j in idx:
                self.gut.write(pos[j], 1.0)
        if neg:
            N = np.stack(neg); hard = np.argsort(-(N[:, 0] + N[:, 1]))     # nearest misses first
            n = min(len(neg), KEEP if pos else KEEP // 4)
            for j in list(hard[: n // 2]) + list(rng.choice(len(neg), n - n // 2, replace=False)):
                self.gut.write(neg[j], -1.0)
        self.pos, self.neg = [], []

    def p(self, x):
        """How much the moment feels like "done": the share of named experience near it that was named so (0 when too
        little lies near)."""
        v, mass, _ = self.gut.value(np.asarray(x, float)[None])
        return float((v[0] + 1) / 2) if mass[0] >= MASS else 0.0

    def feels(self, x):
        """Whether the moment feels like "done": most named experience near it says so, and enough lies near."""
        v, mass, _ = self.gut.value(np.asarray(x, float)[None])
        return bool(mass[0] >= MASS and (v[0] + 1) / 2 >= SURE)
