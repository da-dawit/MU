"""Goals from feel (math/19 §2.6): MU finds a hidden goal, and what it is about, from the reward it feels. MU is Dawit
Chun's idea.

  feel = Feel(n_obj)                       # one per task: what MU believes about where its goal lies
  feel.sense(hand, things, reward, grip)   # every step: where the hand and each thing are, how open the hand is,
                                           # and how good it felt
  who, goal = feel.guess()                 # the hand or a thing (its index), and the place MU now believes is the goal

The ML benchmarks hide the goal (Meta-World+). MU is never told where it is, or which thing it is about. It feels the
reward, and treats the goal as a hidden cause, the way a scientist isolates a variable:
- **All else equal.** MU remembers every moment. It compares two moments that differ in one thing only: the thing moved,
  while the hand held it the same way (the same grip, the same place on it) and everything else stood where it was. Then
  any difference in the reward is about where that thing was. The better moment is a vote for every place nearer to
  where the thing was then, and against every place farther: the children's game "hot and cold". How large the reward
  is, and what else it rewards (the grip, the hand coming to the thing), does not matter, only which moment was better.
  Each moment is compared with a few earlier ones drawn at random, so the evidence grows with all of MU's experience
  of the task, across episodes.
- **About what.** The hand is a hypothesis too: two moments that differ only in where the hand was. If the better of
  those moments is, again and again, the one with the hand nearer to a thing, the reward wants the hand at that thing
  (on the way to the thing's goal): the goal is that thing's. If one place explains them better than nearing any thing,
  and better than any thing's own place explains the thing's moments, the goal is the hand's own (reach).
  The goal is not said to be the hand's while there is a thing MU has not yet moved: an alternative not yet tried is
  not ruled out.
- **Where.** The places are a grid over the arm's whole reach. The goal is believed at the places that win the most
  votes, their middle. A thing that moves only along a path (a drawer, a sliding plate: what the thought experiments
  found) can only meet its goal on that path, so its goal is believed among the places MU has felt it pass through.
The belief lasts the whole task (the benchmark's ten adaptation episodes on one goal, then its evaluation episodes
without reward), so MU feels its way in the first episodes and then goes straight to the goal.
"""
from __future__ import annotations

import numpy as np

LOW, HIGH = np.array([-0.55, 0.30, -0.10]), np.array([0.55, 1.05, 0.50])   # the arm's whole reach (m): a goal may lie
                                                                           # past the table's edge
SPACING = 0.025                 # the grid of places a goal could be (m)
APART = 0.01                    # two moments differ in a thing's place when it moved this far (m)
SAME = 0.01                     # ... and are otherwise the same: no other thing moved this far, the hold changed less (m)
SAME_GRIP = 0.1                 # ... and the hand's opening changed less than this
CHANGE = 1e-3                   # a reward difference smaller than this share of the largest felt is no difference,
NOISE = 1e-3                    # ... nor one smaller than this at all (a reward that hardly moves says nothing)
PARTNERS = 24                   # earlier moments each moment is compared with
MIN_VOTES = 6                   # a hypothesis needs this many votes before it can win
AT_THING = 0.75                 # this share of the hand's votes explained by nearing a thing: the reward wants it there
BETTER = 0.2                    # one place explains the hand's votes this much better than nearing a thing: the hand's
KEEP = 4000                     # the hand's comparisons kept for deciding what the goal is about (the latest)
GIVE_UP = 600                   # steps of trying to move a thing after which it no longer counts as untried


def _grid():
    axes = [np.arange(lo, hi + 1e-9, SPACING) for lo, hi in zip(LOW, HIGH)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


class Feel:
    def __init__(self, n_obj, seed=0):
        self.grid = _grid(); self.n = n_obj; self.rng = np.random.default_rng(seed)
        self.hyp = ["hand"] + list(range(n_obj))
        self.votes = {h: np.zeros(len(self.grid)) for h in self.hyp}
        self.count = {h: 0 for h in self.hyp}
        self.H, self.X, self.G, self.R = [], [], [], []      # every moment: hand, things, opening, reward
        self.scale = 1e-6
        self.hand_pairs = []                                  # the hand's comparisons: (worse, better, things)
        self.paths = set(); self.pairs = {k: [] for k in range(n_obj)}   # constrained things, and their comparisons
        self.explored = {}                                    # steps MU has spent trying to move each thing
        self.level, self.round_best = 0, -np.inf              # how wide MU feels around its belief (unsatisfied)

    def know(self, constrained):
        """Which things move only along a path (from MU's thought experiments)."""
        self.paths = set(constrained)

    def sense(self, hand, things, reward, grip=0.0):
        """One felt moment: the hand's position (3,), each thing's (n, 3), the reward, how open the hand is."""
        hand = np.asarray(hand, float); things = np.asarray(things, float).reshape(self.n, 3); r = float(reward)
        self.scale = max(self.scale, abs(r))
        if self.H:
            for j in self.rng.integers(0, len(self.H), min(PARTNERS, len(self.H))):
                self._compare(self.H[j], self.X[j], self.G[j], self.R[j], hand, things, float(grip), r)
        self.H.append(hand); self.X.append(things); self.G.append(float(grip)); self.R.append(r)

    def _compare(self, h0, x0, g0, r0, h1, x1, g1, r1):
        if abs(r1 - r0) <= max(CHANGE * self.scale, NOISE) or abs(g1 - g0) >= SAME_GRIP:
            return
        better = 1.0 if r1 > r0 else -1.0
        moved = np.linalg.norm(x1 - x0, axis=1) if self.n else np.zeros(0)
        if np.linalg.norm(h1 - h0) > APART and (moved < SAME).all():          # only the hand moved
            self._vote("hand", h0, h1, better)
            w, b = (h0, h1) if better > 0 else (h1, h0); self.hand_pairs.append((w, b, x1.copy()))
            del self.hand_pairs[:-KEEP]
        for k in range(self.n):                                               # only thing k moved, held the same way
            if moved[k] > APART and (np.delete(moved, k) < SAME).all() and \
                    np.linalg.norm((h1 - x1[k]) - (h0 - x0[k])) < SAME:
                self._vote(k, x0[k], x1[k], better)

    def _vote(self, h, p0, p1, better):
        nearer = np.linalg.norm(self.grid - p1, axis=1) < np.linalg.norm(self.grid - p0, axis=1)
        self.votes[h] += np.where(nearer, better, -better); self.count[h] += 1
        if h != "hand":
            self.pairs[h].append((p0.copy(), p1.copy(), better)); del self.pairs[h][:-KEEP]

    def belief(self, h):
        """Where hypothesis h puts the goal (the middle of the places with the most votes), and how consistent its
        votes are (in [-1, 1])."""
        if self.count[h] == 0:
            return None, 0.0
        if h in self.paths and self.pairs[h]:                 # on its path: the places it has been
            C = np.unique(np.round(np.stack([x[h] for x in self.X]) / 0.01) * 0.01, axis=0)
            P0, P1, B = (np.stack([q[j] for q in self.pairs[h]]) for j in (0, 1)), None, None
            P0, P1 = P0; B = np.array([q[2] for q in self.pairs[h]])
            nearer = np.linalg.norm(C[:, None] - P1[None], axis=2) < np.linalg.norm(C[:, None] - P0[None], axis=2)
            V = (np.where(nearer, 1.0, -1.0) * B[None]).sum(1); top = V.max()
            return C[V >= top - 0.5].mean(0), float(top / len(B))
        V = self.votes[h]; top = V.max()
        return self.grid[V >= top - 0.5].mean(0), float(top / self.count[h])

    def about(self):
        """What the goal is about: a thing's index, "hand", or None (not yet felt). See the module's docstring."""
        if self.count["hand"] < MIN_VOTES:
            return None
        agree = [np.mean([np.linalg.norm(b - th[k]) < np.linalg.norm(w - th[k]) for w, b, th in self.hand_pairs])
                 for k in range(self.n)] if self.n else [0.0]
        if max(agree) >= AT_THING:
            return int(np.argmax(agree))
        if any(self.count[k] < MIN_VOTES and self.explored.get(k, 0) < GIVE_UP for k in range(self.n)):
            return None                                       # a thing not yet moved is not ruled out
        c = self.belief("hand")[1]; things = max((self.belief(k)[1] for k in range(self.n)), default=-1.0)
        return "hand" if c >= max(agree) + BETTER and c >= things + BETTER / 2 else None   # the hand explains it best

    def guess(self, default=None):
        """What the goal is about ("hand" or a thing's index) and where MU believes it is; before enough is felt, the
        default (a thing, and a place to explore toward)."""
        who = self.about()
        if who == "hand":
            return "hand", self.belief("hand")[0]
        things = [who] if who is not None else range(self.n)
        scored = [(c, k, p) for k in things for p, c in [self.belief(k)] if p is not None and self.count[k] >= MIN_VOTES]
        if not scored:
            return default
        c, k, p = max(scored, key=lambda x: x[0])
        return k, p
