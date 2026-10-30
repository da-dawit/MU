"""MU-3 with lifelong felt causal stories (math/19 §2.3–2.4, §2.6; ADR-E59). MU is Dawit Chun's idea.

  stories = StoryMemory()                                     # one memory for the robot's whole life, every task
  mind = StoryThinker(wm, hand, memory, E, stories=stories, task="picking"); mind.reset(ob)
  ...  mind.act(ob)  ...
  mind.finish(ob)                                             # at an episode's end: its last attempts become stories

Before each attempt MU sees the scene's causal structure by thought experiments in its own models (mu_probe). It
recalls the stories whose structure fits (mu_story) and takes from them what was felt:
- **the squeeze a block like this needed**, so it grips firmly from the start;
- **how heavy it was**, so the lift carries the load from the first moment, as people scale their lift force from the
  last lift of a like object (Johansson & Westling 1988);
- **the grips that dropped it**: a bad gut feeling about similar grips (somatic markers: Bechara et al. 1997).

After every attempt it writes a story: the scene's graph, the roles (target, support), the sentence of what it did
(pinch, lift, carry, place, as far as it got), what it felt (squeeze, load, height and rate of the grip), and how it
went. Stories are kept for life, across episodes and tasks: MU-3 never wrote its own experience. Each choice names the
analog it came from (K4). The felt details ride in each story's `info`.

What is alike: structure first (the story must map), then size, as people expect weight from size before lifting
(Gordon et al. 1991). Weight itself is invisible until felt, so two blocks that look alike share their felt
parameters until a lift tells them apart.
"""
from __future__ import annotations

import math

import numpy as np

from step1.external import cw_think as TK
from step1.external import mu_probe as MP
from step1.external import mu_story as MS

GOOD = 0.3                 # a story at least this good lends what it felt
MAP_MIN = 0.5              # a story must map at least this well (its score over its own maximum)
SIZE_W = 0.15              # size similarity: exp(-|log size ratio| summed / SIZE_W)
LEND_MIN = 0.2             # stories lend what they felt only when this much like experience backs them
LEND_FLOOR = __import__("os").environ.get("MU_LEND_FLOOR", "1") == "1"   # OBS 5.252: 0, a squeeze lent by the
                           # stories is recorded but is no floor; only what is felt now (a slip, a sink) sets one


def lend_depth(felt_depth, key, d):
    """A squeeze lent by the stories that fit (anticipatory grip force from experience: Gordon et al. 1991). With
    MU_LEND_FLOOR (the default) it becomes a floor for this world's grips, as a slip's does; with MU_LEND_FLOOR=0 it is
    not: what a life squeezed in other tasks, after its own slips, ratcheted up story by story (OBS 5.252), must not
    force this grip harder; the slip and sinking reflexes raise it if this block needs it."""
    if LEND_FLOOR:
        felt_depth[key] = max(felt_depth.get(key, 0.0), d)
GUT_H, GUT_D = 0.1, 0.004  # how near a grip must be to a bad one to share its feeling (height, squeeze)
MARK = 5.0                 # a bad feeling weighs this much more than a good one: it prunes before deliberation
                           # (somatic markers: Damasio 1994; "bad is stronger than good": Baumeister et al. 2001)


def _size_sim(a, b):
    a, b = np.maximum(np.asarray(a, float), 1e-3), np.maximum(np.asarray(b, float), 1e-3)
    return float(math.exp(-np.abs(np.log(a / b)).sum() / SIZE_W))


class StoryThinker(TK.Thinker):
    def __init__(self, wm, hand, memory, E, stories=None, probe_model=None, probe_hand=None, task="", probe=True, **kw):
        super().__init__(wm, hand, memory, E, **kw)
        self.stories = stories if stories is not None else MS.StoryMemory()
        self.probe_model = probe_model if probe_model is not None else wm
        self.probe_hand = probe_hand if probe_hand is not None else hand
        self.task, self.probe_on = task, probe

    def reset(self, ob):
        super().reset(ob)
        E = self.E
        self.graph = [None] * E; self.att = [None] * E; self.analog = [None] * E; self.n_att = np.zeros(E, int)
        self.lent = [dict() for _ in range(E)]            # what recalled stories lent this attempt (K4)
        self.bad = [[] for _ in range(E)]                 # bad grips felt in recalled stories: (hfrac, depth, weight)

    # ------------------------------------------------------------------ seeing and recalling
    def _see(self, ob, w):
        if not self.probe_on or self.probe_model is None:
            return None
        return MP.probe(self.probe_model, self.probe_hand, ob["movable"][w], ob["fixed"][w], ob["tips"][w], device=self.dev)

    def _recall(self, ob, w, block):
        """Felt parameters for world w's block from the stories that fit, before thinking."""
        self.lent[w] = {}; self.bad[w] = []; self.analog[w] = None
        g = self.graph[w]
        if g is None or not len(self.stories):
            return
        size = ob["movable"][w, block, 0:3]
        best_w, depth, load = 0.0, [], []
        for st, m in self.stories.recall(g, target=block, k=6):
            own = MS.map_story(st, st.graph, target=st.roles["target"]).score
            fit = m.score / max(own, 1e-9)
            if fit < MAP_MIN or "felt" not in st.info:
                continue
            wt = fit * _size_sim(st.info["size"], size) * st.strength
            f = st.info["felt"]
            if st.valence >= GOOD:
                depth.append((f["depth"], wt)); load.append((f["load"], wt))
                if wt > best_w:
                    best_w, self.analog[w] = wt, st.source
            elif st.valence < 0:
                self.bad[w].append((f["hfrac"], f["depth"], wt * -st.valence))
        key = (w, block)
        if sum(u for _, u in depth) < LEND_MIN:                   # one far-off story is no prior (Gordon et al. 1991)
            depth, load = [], []
        if depth:
            d = sum(v * u for v, u in depth) / sum(u for _, u in depth)
            lend_depth(self.felt_depth, key, d); self.lent[w]["depth"] = d
        if load:
            ld = sum(v * u for v, u in load) / sum(u for _, u in load)
            if ld > 0:
                self.felt_load[key] = max(self.felt_load.get(key, 0.0), ld); self.lent[w]["load"] = ld

    def _before_think(self, ob, w):
        """After seeing and recalling, before thinking (mu_gut: a bad feeling about the usual way widens the search)."""
        return None

    def _story_gut(self, w, s, cand):
        """A bad feeling about grips near those that went badly in recalled stories."""
        if not self.bad[w]:
            return 0.0
        h, d = float(np.mean(cand["hfrac"])), float(cand["depth"])
        return -MARK * sum(wt * math.exp(-((h - bh) / GUT_H) ** 2 - ((d - bd) / GUT_D) ** 2) for bh, bd, wt in self.bad[w])

    def think(self, ob, worlds):
        mov, fix, gl = ob["movable"], ob["fixed"], ob["goal"]
        for w in worlds:
            self._close(ob, w)                                     # the attempt before this thought is a story now
            sg = TK.subgoals(mov[w], gl[w], fix[w])
            self.graph[w] = self._see(ob, w) if sg else None
            if sg:
                self._recall(ob, w, sg[0]["block"])
                self._before_think(ob, w)
        before = self.attempts.copy()
        super().think(ob, worlds)
        for w in worlds:
            if self.attempts[w] > before[w]:                       # a plan was adopted: a new attempt begins
                self._open(ob, w)

    # ------------------------------------------------------------------ attempts become stories
    def _open(self, ob, w):
        c = self.chosen[w]; b = int(c["subgoal"]["block"]); g = self.graph[w]
        roles = {"target": b}
        if g is not None:
            under = [x for x in range(g.n) if g.has("supports", x, b)]
            if under:
                roles["support"] = under[0]
        self.att[w] = dict(block=b, roles=roles, graph=g, goal=np.array(c["subgoal"]["goal"]),
                           d0=float(np.linalg.norm(ob["movable"][w, b, 3:6] - c["subgoal"]["goal"])),
                           hfrac=float(np.mean(c["hfrac"])), size=ob["movable"][w, b, 0:3].copy(), phases=set(),
                           drops0=sum(e == "drop" for e in self.events[w]), drops=0,
                           analog=self.analog[w] or c.get("source", ""), lent=dict(self.lent[w]))
        self.n_att[w] += 1

    def _close(self, ob, w):
        a = self.att[w]
        if a is None or a["graph"] is None:
            self.att[w] = None; return
        b = a["block"]
        d1 = float(np.linalg.norm(ob["movable"][w, b, 3:6] - a["goal"]))
        reached = d1 < 0.02
        val = 1.0 if reached else float(np.clip((a["d0"] - d1) / max(a["d0"], 1e-6), -1, 1))
        val -= 0.5 * min(a["drops"], 2)
        verbs = [v for v, p in (("pinch", TK.CLOSE), ("lift", TK.LIFT), ("carry", TK.CARRY), ("place", TK.LOWER))
                 if p in a["phases"]]
        felt = dict(depth=float(self.plan.depth[w]) if self.plan is not None else 0.0, load=float(self.load[w]),
                    hfrac=a["hfrac"], rate=float(self.plan.rate[w]) if self.plan is not None else 0.0)
        st = MS.Story(a["graph"], roles=a["roles"], sentence=[(v, "target") for v in verbs], valence=val,
                      strength=1.0 + 0.5 * a["drops"], source=f"{self.task} world {w} attempt {self.n_att[w]}")
        st.info = dict(felt=felt, size=a["size"], analog=a["analog"], lent=a["lent"], reached=reached)
        self.stories.write(st)
        self.att[w] = None

    def act(self, ob):
        out = super().act(ob)
        if self.plan is not None:
            ph = self.phase.cpu().numpy()
            for w in range(self.E):
                a = self.att[w]
                if a is not None:
                    a["phases"].add(int(ph[w])); a["drops"] = sum(e == "drop" for e in self.events[w]) - a["drops0"]
        return out

    def finish(self, ob):
        """At an episode's end, every open attempt becomes a story."""
        for w in range(self.E):
            self._close(ob, w)

