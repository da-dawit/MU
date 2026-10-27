"""MU-3 with the gut and the parent, lived on CausalWorld (math/19 §2.3–2.8, ADR-E59–E60): the two ideas that pay on
Meta-World (the gut +0.05 to +0.09, the parent teaching a scarce child +0.06 to +0.085; OBS 5.192–5.214) in the
TriFinger's mind. MU is Dawit Chun's idea.

  stories, gut = MS.StoryMemory(), MG.Gut()                        # one memory for the whole life, every task
  mind = GutMind(wm, hand, memory, E, stories=stories, gut=gut, task="picking", parent=parent)
  mind.reset(ob); ... mind.act(ob) ...; mind.finish(ob)            # every try becomes a story and felt instances
  save_mind(path, stories, gut); stories, gut, info = load_mind(path)
  test = GutMind(wm, hand, memory, E, stories=stories, gut=gut, frozen=True)    # tests: memory frozen

MU-3 (cw_think) with lifelong felt causal stories (mu_mind.StoryThinker) and the gut (mu_gut.GutThinker), as built
and checked in a toy world (OBS 5.158), made to live a life:
- **A life.** Every try is written as a story: the scene's causal graph, the roles, what MU did, what it felt (the
  squeeze, the load, the grip's height and rate), how it went. It is also written as a felt instance: where the option
  lay in the felt space, and how it went. Every verdict of imagination becomes a weaker instance. One memory holds
  every task and every round.
- **Recall at the scale of a life.** A story is recalled by structure first, then by surface (Gentner 1983; Forbus,
  Gentner & Law 1995): the stories whose roles map onto this scene, ranked by how well they map, how they felt, how
  strongly they were written, and how like the block in size (people expect weight from size: Gordon et al. 1991).
  - StoryMemory.recall looks at only eight stories, chosen by the count of their relation kinds.
  - In CausalWorld nearly every scene is one free, liftable block, so thousands of stories tie on that count.
  - Its eight are then an arbitrary slice of the life (numpy's sort order), not the stories of like blocks.
  - Here every story counts. Stories with the same relations map alike, so each structure is mapped once per recall,
    and the rest is arithmetic over the whole life.
  - What recalled stories lend is mu_mind's: the squeeze and the load of the good ones, a bad feeling about grips
    near those that went badly.
- **The gut's say** (the options' felt values, the gut acting alone when it is sure and calm, dread widening the
  search), as in mu_gut. `lesion` {"gut"} (or MU_LESION=gut) removes it, as on Meta-World (mw_mind.LESION): no felt
  value of an option, no choice by the gut alone, no dread. Everything else stays: the stories' lending, imagination,
  MU-3's own within-episode memory of its drops.
- **Frozen at test.** A frozen mind writes nothing to its lifelong memories (no story, no felt instance). Every test
  world then meets the same mind, whatever the order of the worlds, and nothing is learned from the benchmark.
- **The call and the parent** (`LifeParent`, Meta-World's pattern, mw_parent.MWParent).
  - A try that went badly (its story's valence below mu_mind.GOOD) makes the child look to its parent.
  - A grown MU's saved mind answers before the child's next thought:
    - the first time the child calls in a task, the parent's good stories of that task, at the child's trust
      (mu_parent.Parent.show);
    - at every call, its felt instances near the options the child had for the failed try (social referencing:
      Sorce et al. 1985; Olsson & Phelps 2007).
  - Each instance is shared once in the child's life. mu_parent.Parent.refer writes all instances of the same kind of
    thing at every call; over a life of thousands of calls that would fill the child's capped gut with copies.
"""
from __future__ import annotations

import os, pickle, weakref
from types import SimpleNamespace

import numpy as np

from step1.external import mu_gut as MG
from step1.external import mu_mind as MM
from step1.external import mu_parent as MPa
from step1.external import mu_story as MS

K_RECALL = 6               # stories recalled before each try (as StoryThinker's recall)
TRUST, NEAR = 0.8, 0.3     # the child's trust in its parent; how near (kernel weight) an instance must lie to be shared


def lesions(lesion=None):
    """The lesions in force: `lesion` (a name, or a set of names) if given, else the environment's MU_LESION."""
    if lesion is None:
        lesion = os.environ.get("MU_LESION", "")
    if isinstance(lesion, str):
        lesion = lesion.split(",")
    return set(lesion) - {""}


# ------------------------------------------------------------------------------------------- recall over a life
class StoryIndex:
    """What recall needs of each story of a memory, extended as the memory grows. Each story's structure is the
    relations among its sentence's roles (mu_story._relations) and the roles themselves. Two stories alike in it map
    alike onto any scene, so recall maps one story per structure. Also kept: each structure's score on its own scene,
    and each story's structure, block size, valence, strength and whether it holds what was felt (arrays over the
    life, grown by doubling)."""

    def __init__(self):
        self.n, self.sig, self.rep, self.own = 0, {}, [], []      # structure -> its number; its first story, own score
        self.gid, self.size = np.zeros(0, np.int64), np.zeros((0, 3))
        self.val, self.strength, self.felt = np.zeros(0), np.zeros(0), np.zeros(0, bool)

    def _grow(self, need):
        cap = max(need, 2 * len(self.gid), 256)
        pad = lambda a: np.concatenate([a, np.zeros((cap - len(a),) + a.shape[1:], a.dtype)])
        self.gid, self.size, self.val, self.strength, self.felt = (pad(a) for a in (self.gid, self.size, self.val,
                                                                                    self.strength, self.felt))

    def update(self, stories):
        if len(stories) > len(self.gid):
            self._grow(len(stories))
        for i in range(self.n, len(stories)):
            st = stories.stories[i]
            sig = (tuple(st.used()), tuple(MS._relations(st)))
            if sig not in self.sig:
                self.sig[sig] = len(self.rep); self.rep.append(st)
                self.own.append(MS.map_story(st, st.graph, target=st.roles["target"]).score)
            self.gid[i] = self.sig[sig]; self.size[i] = np.asarray(st.info.get("size", np.ones(3)), float)
            self.val[i], self.strength[i], self.felt[i] = st.valence, st.strength, "felt" in st.info
        self.n = len(stories)
        return self


_INDEX = weakref.WeakKeyDictionary()                     # story memory -> its index (kept beside it, never pickled)


def index(stories):
    ix = _INDEX.get(stories)
    if ix is None or ix.n > len(stories):
        ix = _INDEX[stories] = StoryIndex()
    return ix.update(stories)


# ------------------------------------------------------------------------------------------------------ the mind
class GutMind(MG.GutThinker):
    """MU-3 with lifelong stories and the gut, for a life and its tests (see the module's docstring).

    frozen: nothing is written to the lifelong memories (tests). lesion: {"gut"} removes the gut's say (None: the
    environment's MU_LESION). parent: a LifeParent that answers the child's calls; present (E,) bool says for which
    worlds it is there."""

    def __init__(self, wm, hand, memory, E, frozen=False, lesion=None, parent=None, **kw):
        super().__init__(wm, hand, memory, E, **kw)
        self.frozen, self.lesion, self.parent = bool(frozen), lesions(lesion), parent
        self.present = np.ones(E, bool)
        self.n_calls = self.n_answered = self.n_shown = self.n_shared = 0

    @property
    def gut_off(self):
        return "gut" in self.lesion

    def reset(self, ob):
        super().reset(ob)
        self.options = [None] * self.E                 # where each world's last options lay in the felt space
        self.recalled = [[] for _ in range(self.E)]    # the stories each world's last recall brought back

    # ------------------------------------------------------------------ recall: structure, then surface
    def _recall(self, ob, w, block):
        """Felt parameters for world w's block from the stories that fit (mu_mind.StoryThinker._recall's lending), the
        stories chosen from the whole life: those that map onto this scene, ranked by mapping score x feeling x
        strength x size likeness (see the module's docstring)."""
        self.lent[w] = {}; self.bad[w] = []; self.analog[w] = None; self.recalled[w] = []
        g = self.graph[w]
        if g is None or not len(self.stories):
            return
        ix = index(self.stories); n = ix.n
        g_fit, g_score = np.full(len(ix.rep), -np.inf), np.zeros(len(ix.rep))
        for k, rep in enumerate(ix.rep):                            # each structure mapped once onto this scene
            m = MS.map_story(rep, g, target=block)
            if m is not None:
                g_fit[k], g_score[k] = m.score / max(ix.own[k], 1e-9), m.score
        fit, score = g_fit[ix.gid[:n]], g_score[ix.gid[:n]]
        size = np.maximum(np.asarray(ob["movable"][w, block, 0:3], float), 1e-3)
        sim = np.exp(-np.abs(np.log(np.maximum(ix.size[:n], 1e-3) / size)).sum(1) / MM.SIZE_W)
        ok = (fit >= MM.MAP_MIN) & ix.felt[:n]
        if not ok.any():
            return
        rank = np.where(ok, score * (0.5 + 0.5 * ix.val[:n]) * ix.strength[:n] * sim, -np.inf)
        top = [i for i in np.argsort(-rank, kind="stable")[:K_RECALL] if np.isfinite(rank[i])]
        self.recalled[w] = top
        best_w, depth, load = 0.0, [], []
        for i in top:
            st = self.stories.stories[i]; f = st.info["felt"]
            wt = fit[i] * sim[i] * st.strength
            if st.valence >= MM.GOOD:
                depth.append((f["depth"], wt)); load.append((f["load"], wt))
                if wt > best_w:
                    best_w, self.analog[w] = wt, st.source
            elif st.valence < 0:
                self.bad[w].append((f["hfrac"], f["depth"], wt * -st.valence))
        key = (w, block)
        if sum(u for _, u in depth) < MM.LEND_MIN:                   # one far-off story is no prior
            depth, load = [], []
        if depth:
            d = sum(v * u for v, u in depth) / sum(u for _, u in depth)
            self.felt_depth[key] = max(self.felt_depth.get(key, 0.0), d); self.lent[w]["depth"] = d
        if load:
            ld = sum(v * u for v, u in load) / sum(u for _, u in load)
            if ld > 0:
                self.felt_load[key] = max(self.felt_load.get(key, 0.0), ld); self.lent[w]["load"] = ld

    # ------------------------------------------------------------------ the gut's say, and its lesion
    def _story_gut(self, w, s, cand):
        return 0.0 if self.gut_off else super()._story_gut(w, s, cand)

    def _fast_choice(self, ws, rows):
        if self.gut_off:                                              # every decision thought through
            self.n_slow += len(np.unique(ws)); return {}
        return super()._fast_choice(ws, rows)

    def _before_think(self, ob, w):
        if not self.gut_off:                                          # no dread widening the search
            super()._before_think(ob, w)

    # ------------------------------------------------------------------ writing a life, frozen at test
    def _taught(self, ws, rows, score, imagined):
        if self.parent is not None:                                   # the options each world had, for its call
            for w in np.unique(ws):
                self.options[int(w)] = np.stack([self._x(int(w), rows[i]) for i in np.flatnonzero(ws == w)])
        if not self.frozen:
            super()._taught(ws, rows, score, imagined)

    def _close(self, ob, w):
        """The try before this thought becomes a story and a felt instance (mu_gut); one that went badly makes the
        child look to its parent, who answers before the next thought. Frozen: nothing is written."""
        if self.frozen:
            self.att[w] = None; self.feat[w] = None
            return
        n0 = len(self.stories)
        super()._close(ob, w)
        if len(self.stories) > n0 and self.stories.stories[-1].valence < MM.GOOD:
            self.n_calls += 1
            if self.parent is not None and self.present[w]:
                n_s, n_r = self.parent.answer(self, w)
                self.n_answered += 1; self.n_shown += n_s; self.n_shared += n_r


# ------------------------------------------------------------------------------------------------------ the parent
class LifeParent:
    """A grown MU's stories and gut (its life's saved mind) teaching a child through the child's life (see the
    module's docstring). Its memory does not change while it teaches. It teaches only the life's tasks in the life's
    worlds (space A, P10 and P10d), and never at test."""

    def __init__(self, stories, gut, trust=TRUST, near=NEAR):
        self.stories, self.gut, self.trust, self.near = stories, gut, trust, near
        self.teller = MPa.Parent(SimpleNamespace(stories=stories, intuition=gut), trust=trust)
        self.shown, self.shared, self.calls = set(), set(), 0

    def answer(self, child, w):
        """The child (a GutMind) called after a failed try in world w: show (once per task), then refer. Returns how
        many stories were shown and felt instances shared."""
        self.calls += 1; n_show = 0
        if child.task not in self.shown:
            self.shown.add(child.task); n_show = self.teller.show(child.stories, tasks={child.task})
        return n_show, self.refer(child.intuition, child.options[w])

    def refer(self, child_gut, X):
        """The parent's felt instances near any of the child's options X (rows of the gut's felt space; kernel weight
        above `near`), each written into the child's gut once, at the child's trust."""
        if not len(self.gut) or X is None or not len(X):
            return 0
        M = self.gut._arrays()[0]
        d2 = ((M[:, None, :] - np.asarray(X, float)[None]) ** 2).sum(-1).min(1)
        n = 0
        for j in np.flatnonzero(np.exp(-d2 / (2 * self.gut.bw ** 2)) > self.near):
            if int(j) in self.shared:
                continue
            self.shared.add(int(j)); child_gut.write(self.gut.X[j], self.gut.v[j], self.gut.w[j] * self.trust); n += 1
        return n


# ------------------------------------------------------------------------------------------------- a life's mind
def save_mind(path, stories, gut, motor=None, **info):
    """What a life grew (its stories and its gut, with notes on the life; with learned grips its motor gut, cw_motor),
    written whole or not at all: a child's life may read it as its parent."""
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(stories=stories, gut=gut, info=info, **({} if motor is None else {"motor": motor})), f)
    os.replace(tmp, path)


def load_mind(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["stories"], d["gut"], d.get("info", {})


def load_motor(path):
    """A life's motor gut (cw_motor.GripMotor), or None for a life with the designed grip."""
    with open(path, "rb") as f:
        return pickle.load(f).get("motor")
