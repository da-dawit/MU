"""The MU jump: stuck, MU steps outside its framing and re-describes the problem (OBS 5.182, ADR-E72; IDEA.md; math/16
§3.4; math/19 §2.4 step 6). MU is Dawit Chun's idea.

  imp = Impasse()                               # one per task: the feeling of being stuck
  imp.episode_end(best, met, felt_success)      # after each adaptation episode: how far it got against before
  jumps = Jumps()                               # the felt memory of MU's own past jumps, kept for life
  frame = jumps.choose(x, applicable, tried)    # stuck: which re-description, by what jumping did in situations like x
  jumps.remember(x, frame, value)               # and what this one did, felt

In Godel, Escher, Bach the MU puzzle cannot be solved from inside its rules; one sees that only by stepping outside
the system. People stuck on a problem do the same: an impasse makes them change how they represent it (Ohlsson 1992;
Knoblich et al. 1999), and the solution often comes suddenly after. MU felt its way to most goals by hot and cold,
inside one framing: the goal is a place for the thing it believes the goal is about. Where that framing cannot reach
the goal, more hot and cold does not help.

**The impasse** (emotion). After each adaptation episode MU feels its progress: how far the best reward of the episode
went beyond the best it had felt before in the task, against what success feels like (`felt_success`). This is the
realised value against what the framing predicted, as an average that forgets (math/16 §3.4), counted from the
second episode. MU is stuck when progress stays near zero for two episodes while the task has not felt like success.

**Re-descriptions** (frames), each a different account of what the goal is:
- `analogy`: the goal stands to what MU sees as goals stood in scenes it was shown (mw_relate: "behind the wall",
  "on the peg", "in the hole", mapped structure onto structure); with schemas (MU_SCHEMA, mw_mind), as what the goals
  of different tasks shared puts it, tried first where a schema binds, as an experiment in quarantine;
- `end`: the goal is the end of the path of the thing on a path (a mechanism is done at its stop);
- `up`: the goal is higher than where MU believes (a thing lifted off, or out of something);
- `other`: the goal is about another thing;
- `onto`: the goal is on or in a structure MU sees (mw_see), not a point in the open;
- `doubt`: everything MU believes about this goal is wrong: feel it out again from nothing;
- `continue`: no jump; go on as before (math/16 §3.4: one of the meta-choices, remembered like the others, so MU
  can learn that where jumping did harm, staying with its framing was better).
A frame acts for one adaptation episode. If it brought the reward beyond what had been felt, MU keeps it for the next
one; if not, the next impasse chooses another. Doubting all that brought nothing is regretted: MU goes back to what it
believed before (an impasse is not always real: in handle-pull-side MU had often succeeded at a reward that does not
feel like success, OBS 5.182).

**Chosen from felt memory of jumping** (math/16 §3.4). What each jump did (success, or how far its episode's reward
went beyond what the framing predicted: the level of the last two episodes) is kept as felt instances keyed by the
situation: whether the thing moves on a path or freely,
whether there is another thing, how near success the task got, how late in adaptation. Stuck, MU chooses the frame
whose remembered value in situations like this is best, as it chooses movements. With nothing remembered, it takes the
next frame in the order above. Practice is where it learns what jumping does; at test time it only remembers.
"""
from __future__ import annotations

import numpy as np

from step1.external.mu_gut import Gut

FRAMES = ("analogy", "end", "up", "other", "onto", "doubt", "continue")
FORGET = 0.5          # progress is an average that forgets this much each episode
FLAT = 0.02           # progress below this share of what success feels like is no progress
PATIENCE = 2          # ... for this many episodes in a row: stuck
KEEP = 0.1            # a frame whose value was above this is kept for the next episode
REACH = 0.4           # `end`: the far end of a path is sought this far along it (the stop ends it sooner) (m)
UP = 0.15             # `up`: this much higher (m)
MASS = 1.0            # remembered jumps count only when this much of them lie near the situation


class Impasse:
    """The feeling of being stuck, for one task."""

    def __init__(self):
        self.best, self.progress, self.flat, self.episodes = -np.inf, 0.0, 0, 0
        self.frame, self.before, self.tried = None, None, []      # the frame acting now, what was expected of it
        self.recent = []                                           # the last episodes' best rewards
        self.log = []                                              # (episode, frame, value): the jumps made

    def episode_end(self, best, met, felt_success):
        """After an adaptation episode: its best reward, whether the task has felt like success."""
        fs = max(float(felt_success or 10.0), 1e-6)
        if np.isfinite(self.best):                                 # (the first episode sets what came before)
            gain = max(best - self.best, 0.0) / fs
            self.progress = FORGET * self.progress + (1 - FORGET) * gain
            self.flat = 0 if (gain > FLAT or met) else self.flat + 1
        self.best = max(self.best, best); self.episodes += 1; self.recent = (self.recent + [best])[-2:]

    def expected(self):
        """What the framing predicts an episode will reach: the level of the last two (the plateau)."""
        return float(np.mean(self.recent)) if self.recent else self.best

    def stuck(self, met):
        return not met and self.flat >= PATIENCE and self.progress < FLAT


def situation(constrained, free, others, best, felt_success, episode):
    """What a jump is remembered by: the thing on a path or free, another thing there, how near success, how late."""
    fs = max(float(felt_success or 10.0), 1e-6)
    return np.array([float(constrained), float(free), float(others), np.clip(best / fs, 0, 1.2), episode / 10.0])


class Jumps:
    """The felt memory of MU's own jumps."""

    def __init__(self):
        self.mem = {f: Gut(bandwidth=0.3, cap=5000) for f in FRAMES}
        self.made = {f: 0 for f in FRAMES}

    def choose(self, x, applicable, tried=()):
        """The frame to jump to: the applicable one not tried in this task whose remembered value near x is best;
        the first in FRAMES' order among those with nothing remembered, after any remembered as good."""
        best, pick = -np.inf, None
        for i, f in enumerate(FRAMES):
            if f not in applicable or f in tried:
                continue
            if f not in self.mem:                                       # (a frame newer than this memory)
                self.mem[f] = Gut(bandwidth=0.3, cap=5000); self.made[f] = 0
            v, mass, _ = self.mem[f].value(x[None])
            score = float(v[0]) if mass[0] >= MASS else -0.05 - 0.01 * i   # unknown: a little below indifferent,
            if score > best:                                                # in the order above
                best, pick = score, f
        return pick

    def remember(self, x, frame, value):
        if frame not in self.mem:
            self.mem[frame] = Gut(bandwidth=0.3, cap=5000); self.made[frame] = 0
        self.mem[frame].write(x, float(np.clip(value, -1.0, 1.0))); self.made[frame] += 1


def value_of(best_after, best_before, felt_success, met):
    """What a jump did: success, or how far it took the reward beyond what had been felt (against success)."""
    if met:
        return 1.0
    fs = max(float(felt_success or 10.0), 1e-6)
    return float(np.clip((best_after - best_before) / fs * 5.0, -1.0, 1.0))
