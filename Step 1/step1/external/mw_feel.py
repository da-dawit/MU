"""Goals from feel (math/19 §2.6): MU finds a hidden goal, and what it is about, from the reward it feels. MU is Dawit
Chun's idea.

  feel = Feel(n_obj)                       # one per task: what MU believes about where its goal lies
  feel.sense(hand, things, reward, grip)   # every step: where the hand and each thing are, how open the hand is,
                                           # and how good it felt
  who, goal = feel.guess()                 # the hand or a thing (its index), and the place MU now believes is the goal

The ML benchmarks hide the goal (Meta-World+). MU is never told where it is, or which thing it is about. It feels the
reward, and treats the goal as a hidden cause, the way a scientist isolates a variable:
- **All else equal.** MU remembers every moment. It compares two moments that differ in one thing only: the thing moved,
  while the hand held it the same way (the same grip, the same place on it), it was turned the same way, and everything
  else stood where it was (a thing tilted as it is lifted changes two things at once: TURN). Then
  any difference in the reward is about where that thing was. The better moment is a vote for every place nearer to
  where the thing was then, and against every place farther: the children's game "hot and cold". How large the reward
  is, and what else it rewards (the grip, the hand coming to the thing), does not matter, only which moment was better.
  Each moment is compared with a few earlier ones drawn at random, so the evidence grows with all of MU's experience
  of the task, across episodes, and with a few just before it (RECENT): the moments of one press or one carry, which
  share how the hand holds the thing, and which a random draw from thousands of moments rarely finds.
- **About what.** The hand is a hypothesis too: two moments that differ only in where the hand was. If the better of
  those moments is, again and again, the one with the hand nearer to a thing, the reward wants the hand at that thing
  (on the way to the thing's goal): the goal is that thing's. If one place explains them better than nearing any thing,
  and better than any thing's own place explains the thing's moments, the goal is the hand's own (reach).
  The goal is not said to be the hand's while there is a thing MU has not yet moved: an alternative not yet tried is
  not ruled out.
- **Where.** The places are a grid over the arm's whole reach. The goal is believed at the places that win the most
  votes, their middle. A thing that moves only along a path (a drawer, a sliding plate: what the thought experiments
  found) can only meet its goal on that path, so its goal is believed among the places MU has felt it pass through.
- **Warmest first.** Many rewards come in stages (reach the thing, grasp it, lift it, then bring it to its goal), and
  most moments are spent in the early ones. A comparison counts more the nearer its better moment is to the best
  reward felt so far (LEVEL_K), and older comparisons fade whenever a new best is felt. So the belief follows the
  warmest region felt, not the most visited one: hot and cold as a person plays it.
- **Two readings, tested** (TWO). Every comparison alike follows a slope that holds everywhere, even past the warmest
  place felt (a thing lifted off a peg is first tilted, which feels worse, before it is free); warmest first follows
  stages. When the two put the goal apart, MU acts on one (in turn, or warmest first and the other only after PATIENCE
  episodes that did not feel like success), and from then on believes the one that made it feel what success feels
  like.
The belief lasts the whole task (the benchmark's ten adaptation episodes on one goal, then its evaluation episodes
without reward), so MU feels its way in the first episodes and then goes straight to the goal.
"""
from __future__ import annotations

import os

import numpy as np

LOW, HIGH = np.array([-0.55, 0.30, -0.10]), np.array([0.55, 1.05, 0.50])   # the arm's whole reach (m): a goal may lie
                                                                           # past the table's edge
SPACING = 0.025                 # the grid of places a goal could be (m)
APART = 0.01                    # two moments differ in a thing's place when it moved this far (m)
SAME = 0.01                     # ... and are otherwise the same: no other thing moved this far, the hold changed less (m)
SAME_GRIP = 0.1                 # ... and the hand's opening changed less than this
CHANGE = 1e-3                   # a reward difference smaller than this share of the largest felt is no difference,
NOISE = 1e-3                    # ... nor one smaller than this at all (a reward that hardly moves says nothing)
PARTNERS = 24                   # earlier moments each moment is compared with, drawn at random
RECENT = (2, 4, 8, 16, 32)      # ... and these many steps back: two moments of one press or one carry share the hold,
RECENTS = os.environ.get("MU_FEEL_RECENT", "1") == "1"   # which random partners from thousands of moments rarely do
MIN_VOTES = 6                   # a hypothesis needs this many votes before it can win
AT_THING = 0.75                 # this share of the hand's votes explained by nearing a thing: the reward wants it there
BETTER = 0.2                    # one place explains the hand's votes this much better than nearing a thing: the hand's
KEEP = 4000                     # the hand's comparisons kept for deciding what the goal is about (the latest)
GIVE_UP = 600                   # steps of trying to move a thing after which it no longer counts as untried
TURN = 0.05                     # ... and no thing turned more than this (rad)
TURNS = os.environ.get("MU_FEEL_TURN", "0") == "1"    # turned the same way is part of all else equal (off: a puck
                                                      # that spins loses comparisons that were good, OBS 5.170)
LEVEL = os.environ.get("MU_FEEL_LEVEL", "1") == "1"   # warmest first (see the docstring); 0: every comparison alike
LEVEL_K = 6.0                   # a comparison counts exp(LEVEL_K (r / best - 1)), r its better moment's reward
LEVEL_MIN = 3.0                 # ... once this much weight is felt; before that, every comparison alike
TWO = os.environ.get("MU_FEEL_TWO", "0")        # two ways of reading the votes, tested against each other (below):
                                                #   "1" in turn, "2" warmest first, the other after PATIENCE episodes
                                                #   that did not feel like success; "0" off
PATIENCE = 4                    # ... episodes acted on warmest first before MU tries the other reading
SPLIT = 0.05                    # ... they are two beliefs when they put the goal this far apart (m)
CELLS = os.environ.get("MU_FEEL_CELLS", "0") == "1"   # every region of experience has an equal say (see belief)
FAST = os.environ.get("MU_FEEL_FAST", "1") == "1"     # the same votes, computed faster: a place is nearer p1 than p0
                                                      # when 2 g.(p0 - p1) < |p0|^2 - |p1|^2 (one product per place,
                                                      # not two distances; 15x on a box whose memory 96 workers share)
CELL = 0.03                     # ... a region: comparisons whose middle falls in the same cube this wide (m)
CELL_POW = 0.5                  # ... a region with n comparisons counts as n ** CELL_POW of them, in their mean


def _grid():
    axes = [np.arange(lo, hi + 1e-9, SPACING) for lo, hi in zip(LOW, HIGH)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


class Feel:
    def __init__(self, n_obj, seed=0):
        self.grid = _grid(); self.n = n_obj; self.rng = np.random.default_rng(seed)
        self.hyp = ["hand"] + list(range(n_obj))
        self.votes = {h: np.zeros(len(self.grid)) for h in self.hyp}
        self.lvotes = {h: np.zeros(len(self.grid)) for h in self.hyp}   # the same votes, warmest first
        self.lmass = {h: 0.0 for h in self.hyp}
        self.cvotes = {h: {} for h in self.hyp}               # the same votes, by region: cell -> [votes, n]
        self.mode = None                                      # which reading MU acts on now: "all", "warm" (TWO)
        self.record = {"all": [0, 0], "warm": [0, 0]}         # ... episodes acted on each, and those felt to succeed
        self.ep_best, self.success, self.reward_felt = -np.inf, None, False
        self.count = {h: 0 for h in self.hyp}
        self.H, self.X, self.G, self.R = [], [], [], []      # every moment: hand, things, opening, reward
        self.Q = []                                           # ... and how each thing is turned (unit quaternions)
        self.scale = 1e-6
        self.hand_pairs = []                                  # the hand's comparisons: (worse, better, things)
        self.paths = set(); self.pairs = {k: [] for k in range(n_obj)}   # constrained things, and their comparisons
        self.explored = {}                                    # steps MU has spent trying to move each thing
        self.level, self.round_best = 0, -np.inf              # how wide MU feels around its belief (unsatisfied)
        self.around, self.cycled = 0, 0                       # which way it feels around next, across episodes
        self.probe_r, self.pattern = {}, None                 # how each way felt; going further the warmest way
        self.won_at = None                                    # where the hand and things were when it last felt like
                                                              # success: (hand (3,), things (n, 3))
        self.won_try = None                                   # ... and the try that brought it: verb, aim, about what
        self.told = None                                      # where a parent pointed: the goal's place, if shown
        self.search = None                                    # the near-miss search, across evaluation episodes
        self.insight = None                                   # a success to explain, by experiment (mw_insight)
        self.impasse = None                                   # the feeling of being stuck (mw_jump)

    _BELIEF = ("votes", "lvotes", "lmass", "cvotes", "count", "hand_pairs", "pairs", "explored", "level", "round_best",
               "around", "cycled", "probe_r", "pattern", "won_at", "won_try", "told")

    def beliefs(self):
        """A copy of what MU believes about where the goal lies (to go back to, mw_jump's regret)."""
        import copy
        return {a: copy.deepcopy(getattr(self, a)) for a in self._BELIEF}

    def believe(self, saved):
        """Back to beliefs kept by beliefs(): the jump made things worse (regret)."""
        for a, v in saved.items():
            setattr(self, a, v)

    def forget(self):
        """Doubt all (the MU jump's `doubt`): what MU believed about where the goal lies, and what it had tried, is
        let go, to be felt out again; the moments it remembers, what moves along a path, insight and the impasse stay."""
        self.votes = {h: np.zeros(len(self.grid)) for h in self.hyp}
        self.lvotes = {h: np.zeros(len(self.grid)) for h in self.hyp}; self.lmass = {h: 0.0 for h in self.hyp}
        self.cvotes = {h: {} for h in self.hyp}; self.count = {h: 0 for h in self.hyp}
        self.hand_pairs = []; self.pairs = {k: [] for k in range(self.n)}; self.explored = {}
        self.level, self.round_best, self.around, self.cycled = 0, -np.inf, 0, 0
        self.probe_r, self.pattern, self.won_at, self.won_try, self.told = {}, None, None, None, None

    def know(self, constrained):
        """Which things move only along a path (from MU's thought experiments)."""
        self.paths = set(constrained)

    def sense(self, hand, things, reward, grip=0.0, turns=None):
        """One felt moment: the hand's position (3,), each thing's (n, 3), the reward, how open the hand is, and how
        each thing is turned (n, 4) quaternions, when known."""
        hand = np.asarray(hand, float); things = np.asarray(things, float).reshape(self.n, 3); r = float(reward)
        self.ep_best = max(self.ep_best, r); q = None
        if turns is not None and TURNS:
            q = np.asarray(turns, float).reshape(self.n, 4)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        if abs(r) > self.scale:                               # a new best: what was felt before fades
            f = float(np.exp(LEVEL_K * (self.scale / abs(r) - 1.0)))
            for h in self.hyp:
                self.lvotes[h] *= f; self.lmass[h] *= f
        self.scale = max(self.scale, abs(r))
        if self.H:
            js = list(self.rng.integers(0, len(self.H), min(PARTNERS, len(self.H))))
            if RECENTS:
                js += [len(self.H) - b for b in RECENT if b <= len(self.H)]
            for j in js:
                self._compare(self.H[j], self.X[j], self.G[j], self.R[j], hand, things, float(grip), r,
                              self.Q[j], q)
        self.H.append(hand); self.X.append(things); self.G.append(float(grip)); self.R.append(r); self.Q.append(q)

    def _compare(self, h0, x0, g0, r0, h1, x1, g1, r1, q0=None, q1=None):
        if abs(r1 - r0) <= max(CHANGE * self.scale, NOISE) or abs(g1 - g0) >= SAME_GRIP:
            return
        if q0 is not None and q1 is not None and self.n and \
                (2 * np.arccos(np.clip(np.abs((q0 * q1).sum(1)), 0.0, 1.0)) > TURN).any():
            return                                            # a thing turned: not all else equal
        better = 1.0 if r1 > r0 else -1.0; top = max(r0, r1)
        moved = np.linalg.norm(x1 - x0, axis=1) if self.n else np.zeros(0)
        if np.linalg.norm(h1 - h0) > APART and (moved < SAME).all():          # only the hand moved
            self._vote("hand", h0, h1, better, top)
            w, b = (h0, h1) if better > 0 else (h1, h0); self.hand_pairs.append((w, b, x1.copy()))
            del self.hand_pairs[:-KEEP]
        for k in range(self.n):                                               # only thing k moved, held the same way
            if moved[k] > APART and (np.delete(moved, k) < SAME).all() and \
                    np.linalg.norm((h1 - x1[k]) - (h0 - x0[k])) < SAME:
                self._vote(k, x0[k], x1[k], better, top)

    def _vote(self, h, p0, p1, better, top=0.0):
        if FAST:
            nearer = self.grid @ (2.0 * (p0 - p1)) < float(p0 @ p0 - p1 @ p1)
        else:
            nearer = np.linalg.norm(self.grid - p1, axis=1) < np.linalg.norm(self.grid - p0, axis=1)
        vote = np.where(nearer, better, -better); self.votes[h] += vote; self.count[h] += 1
        w = float(np.exp(LEVEL_K * (top / self.scale - 1.0))); self.lvotes[h] += w * vote; self.lmass[h] += w
        if CELLS and h != "hand":
            c = tuple(np.floor((p0 + p1) / 2 / CELL).astype(int))
            e = self.cvotes[h].get(c)
            if e is None:
                e = self.cvotes[h][c] = [np.zeros(len(self.grid), np.float32), 0]
            e[0] += vote; e[1] += 1
        if h != "hand":
            self.pairs[h].append((p0.copy(), p1.copy(), better, top)); del self.pairs[h][:-KEEP]

    def belief(self, h):
        """Where hypothesis h puts the goal (the middle of the places with the most votes, warmest first), and how
        consistent its votes are (in [-1, 1], every comparison alike). Where a parent pointed, there."""
        if self.told is not None and self.count[h] > 0:
            return np.asarray(self.told, float).copy(), float(self.votes[h].max() / self.count[h])
        if self.count[h] == 0:
            return None, 0.0
        if h in self.paths and self.pairs[h]:                 # on its path: the places it has been
            C = np.unique(np.round(np.stack([x[h] for x in self.X]) / 0.01) * 0.01, axis=0)
            P0 = np.stack([q[0] for q in self.pairs[h]]); P1 = np.stack([q[1] for q in self.pairs[h]])
            B = np.array([q[2] for q in self.pairs[h]]); T = np.array([q[3] for q in self.pairs[h]])
            nearer = np.linalg.norm(C[:, None] - P1[None], axis=2) < np.linalg.norm(C[:, None] - P0[None], axis=2)
            S = np.where(nearer, 1.0, -1.0) * B[None]; V = S.sum(1); c = float(V.max() / len(B))
            W = np.exp(LEVEL_K * (T / self.scale - 1.0))
            if LEVEL and W.sum() >= LEVEL_MIN:
                V = (S * W[None]).sum(1)
            return C[V >= V.max() - 0.5].mean(0), c
        c = float(self.votes[h].max() / self.count[h])
        if TWO != "0" and self.mode is not None:              # the reading MU acts on now
            warm = self.mode == "warm" and self.lmass[h] >= LEVEL_MIN
            V = self.lvotes[h] if warm else self.votes[h]
            return self.grid[V >= V.max() - 0.5].mean(0), c
        if CELLS and self.cvotes[h]:                          # each region: the mean of its votes, counted as n ** POW
            V = sum(e[0].astype(np.float64) * (e[1] ** CELL_POW / e[1]) for e in self.cvotes[h].values())
            return self.grid[V >= V.max() - 0.5].mean(0), c
        V = self.lvotes[h] if LEVEL and self.lmass[h] >= LEVEL_MIN else self.votes[h]
        return self.grid[V >= V.max() - 0.5].mean(0), c

    def apart(self):
        """Whether the two readings put the goal of what it is about far apart."""
        got = self.guess()
        if got is None or got[0] == "hand":
            return False
        k, m = got[0], self.mode
        self.mode = "all"; a = self.belief(k)[0]; self.mode = "warm"; b = self.belief(k)[0]; self.mode = m
        return a is not None and b is not None and float(np.linalg.norm(a - b)) > SPLIT

    def start_episode(self, reward_felt, success=None):
        """Which reading to act on this episode (TWO). With the reward felt: one that made it feel success, else the
        one acted on less (all first). Without: the one felt to succeed more often (all among equals). success: the
        reward that feels like success (learned in practice), or None."""
        self.ep_best, self.success, self.reward_felt = -np.inf, success, reward_felt
        if TWO == "0":
            return
        first = "all" if TWO == "1" else "warm"               # the reading preferred among equals
        self.mode = None
        if not self.apart():
            self.mode = first; return
        rate = {m: w / t if t else 0.0 for m, (t, w) in self.record.items()}
        if reward_felt and not any(w for _, w in self.record.values()):
            if TWO == "1":
                self.mode = min(("all", "warm"), key=lambda m: self.record[m][0])
            else:                                             # persist, then try the other explanation
                self.mode = "warm" if self.record["warm"][0] < PATIENCE else "all"
        else:
            self.mode = max(("all", "warm"), key=lambda m: (rate[m], m == first))

    def end_episode(self):
        if TWO != "0" and self.reward_felt and self.mode is not None and self.success is not None:
            self.record[self.mode][0] += 1; self.record[self.mode][1] += int(self.ep_best >= self.success)

    def about(self):
        """What the goal is about: a thing's index, "hand", or None (not yet felt). See the module's docstring."""
        if self.count["hand"] < MIN_VOTES:
            return None
        if FAST and self.hand_pairs and self.n:                # (the same comparisons, all at once)
            Wp = np.stack([q[0] for q in self.hand_pairs]); Bp = np.stack([q[1] for q in self.hand_pairs])
            TH = np.stack([q[2] for q in self.hand_pairs])
            agree = [float(np.mean(np.linalg.norm(Bp - TH[:, k], axis=1) < np.linalg.norm(Wp - TH[:, k], axis=1)))
                     for k in range(self.n)]
        else:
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
