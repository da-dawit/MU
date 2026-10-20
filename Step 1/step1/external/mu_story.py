"""Felt causal stories, and isomorphic thinking over them (math/19 §2.3–2.4, ADR-E59). MU is Dawit Chun's idea.

  story = Story(graph, roles={"target": 1, "tool": 0}, sentence=[("pinch", "tool"), ("push_with", "tool", "target")])
  memory = StoryMemory(); memory.write(story)                   # written once; kept for life
  best = memory.recall(graph_now, target=2)                     # [(story, Mapping)], best first
  plan = infer(best[0][0], best[0][1])                          # the story's sentence, bound to this scene's objects

A story is not a grip. It holds:
- the scene's causal graph at the start (mu_probe.SceneGraph: found by thought experiments);
- the roles its objects played: target (the thing the goal is about), tool, obstacle, support;
- the action sentence, in role terms;
- how it felt (its valence, and the emotional arc when the feeling is running).

Mapping a story onto a new scene follows structure mapping (Gentner 1983; Falkenhainer, Forbus & Gentner 1989) under
the three constraints of multiconstraint theory (Holyoak & Thagard 1989):
- **structure.** Every relation among the story's role objects that also holds between their images counts.
  Relations that tie two roles of the sentence together, a causal chain like tool(tool, target), count double:
  systematicity.
- **similarity.** A relation that is not there but has a near kind there counts less its slippage distance, as in
  Copycat (Hofstadter & Mitchell 1995): free and constrained are near, liftable and unliftable are far apart.
- **purpose.** The story's target is bound to what this scene's goal is about.

Nothing about positions, sizes, colours or order enters: a story maps by what things do, not by what they look like.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from step1.external.mu_probe import SceneGraph

GROUPS = {"mobility": ("free", "constrained", "fixed"), "lifting": ("liftable", "unliftable"),
          "goal": ("goal_level", "goal_raised", "goal_sunken", "goal_inside", "goal_in_air"),   # (mw_probe)
          "straight": ("straight_clear", "straight_blocked"), "over": ("over_clear", "over_blocked")}
SLIP = {frozenset(("free", "constrained")): 0.4, frozenset(("constrained", "fixed")): 0.8,
        frozenset(("free", "fixed")): 1.0, frozenset(("liftable", "unliftable")): 0.9,
        frozenset(("goal_level", "goal_raised")): 0.6, frozenset(("goal_level", "goal_sunken")): 0.6,
        frozenset(("goal_raised", "goal_in_air")): 0.6, frozenset(("goal_level", "goal_in_air")): 0.8,
        frozenset(("goal_raised", "goal_sunken")): 0.9, frozenset(("goal_sunken", "goal_in_air")): 1.0,
        frozenset(("goal_inside", "goal_sunken")): 0.5, frozenset(("goal_inside", "goal_raised")): 0.7,
        frozenset(("goal_inside", "goal_level")): 0.8, frozenset(("goal_inside", "goal_in_air")): 1.0,
        frozenset(("straight_clear", "straight_blocked")): 0.9, frozenset(("over_clear", "over_blocked")): 0.9}
CHAIN = 2.0                 # a relation that ties two of the sentence's roles counts this much (systematicity)
MISSING = 0.5               # a story's relation with no counterpart costs this share of its weight


def _slip(a, b):
    return 0.0 if a == b else SLIP.get(frozenset((a, b)), 1.0)


def _unary(g: SceneGraph, x, group):
    """The kind of x in a group (its mobility or its lifting), or None."""
    best, s = None, 0.0
    for k in GROUPS[group]:
        v = g.rel.get((k, x), 0.0)
        if v >= 0.5 and v > s:
            best, s = k, v
    return best


@dataclass
class Story:
    graph: SceneGraph
    roles: dict                               # role -> object index in the story's own scene
    sentence: list                            # [(verb, role, ...)]: what was done, in role terms
    valence: float = 1.0                      # how it felt (higher is better)
    strength: float = 1.0                     # how strongly it was written (relief, salience)
    arc: list = field(default_factory=list)   # the feeling over the story, when it is running
    source: str = ""
    info: dict = field(default_factory=dict)  # what was felt (squeeze, load, grip), the object's size, the analog used

    def used(self):
        """The roles the sentence acts on, plus the target."""
        r = {"target"} | {w for step in self.sentence for w in step[1:] if w in self.roles}
        return sorted(r & set(self.roles))


@dataclass
class Mapping:
    binding: dict          # role -> object index in the new scene
    score: float           # higher is better; the story's own graph mapped onto itself scores its maximum
    matched: list          # relations carried over
    slips: list            # (story relation, the near kind found instead)
    missing: list          # story relations with no counterpart

    def explain(self, story, names=None):
        nm = (lambda i: names[i]) if names else (lambda i: f"object {i}")
        roles = ", ".join(f"{r} = {nm(i)}" for r, i in sorted(self.binding.items()))
        return (f"mapped '{story.source}' ({roles}): {len(self.matched)} relations carried over, "
                f"{len(self.slips)} slipped, {len(self.missing)} missing; score {self.score:.2f}")


def _relations(story):
    """The story's relations among the objects its sentence used, each with its weight: (kind, roles, weight)."""
    used = story.used(); obj = {story.roles[r]: r for r in used}
    out = []
    for group in GROUPS:
        for r in used:
            k = _unary(story.graph, story.roles[r], group)
            if k is not None:
                out.append((k, (r,), 1.0))
    for key, v in story.graph.rel.items():
        if len(key) == 3 and v >= 0.5 and key[1] in obj and key[2] in obj:
            out.append((key[0], (obj[key[1]], obj[key[2]]), CHAIN))
    return out


def score(story, g: SceneGraph, binding):
    """How well a binding (role -> object of g) carries the story's structure over (see the module's docstring)."""
    matched, slips, missing, total = [], [], [], 0.0
    for kind, roles, w in _relations(story):
        args = tuple(binding[r] for r in roles)
        if len(args) == 1:
            group = next(gr for gr, ks in GROUPS.items() if kind in ks)
            here = _unary(g, args[0], group)
            if here == kind:
                total += w; matched.append((kind, roles))
            elif here is not None and _slip(kind, here) < 1.0:
                total += w * (1 - _slip(kind, here)); slips.append(((kind, roles), here))
            else:
                total -= MISSING * w; missing.append((kind, roles))
        else:
            if g.rel.get((kind, *args), 0.0) >= 0.5:
                total += w; matched.append((kind, roles))
            else:
                total -= MISSING * w; missing.append((kind, roles))
    return Mapping(dict(binding), total, matched, slips, missing)


def map_story(story, g: SceneGraph, target=None):
    """The best binding of the story's roles onto g's objects: every injective binding tried (a story has a few roles,
    a scene a few objects), the target bound to `target` when the scene's goal says what it is about."""
    used = story.used(); others = [r for r in used if r != "target"]
    targets = [target] if target is not None else range(g.n)
    best = None
    for t in targets:
        free = [i for i in range(g.n) if i != t]
        for combo in itertools.permutations(free, len(others)):
            m = score(story, g, {"target": t, **dict(zip(others, combo))})
            if best is None or m.score > best.score:
                best = m
    return best


def infer(story, m: Mapping):
    """Candidate inference: the story's sentence with this scene's objects in its roles."""
    return [(step[0], *[m.binding.get(w, w) for w in step[1:]]) for step in story.sentence]


class StoryMemory:
    """Felt causal stories, written once and kept for life (MU-3 never wrote its own experience; math/19 §2.3).
    Recall is two-stage (MAC/FAC: Forbus, Gentner & Law 1995): a cheap count of relation kinds picks candidates, and
    structure mapping ranks them, weighted by how the story felt and how strongly it was written."""

    def __init__(self):
        self.stories: list[Story] = []

    def __len__(self):
        return len(self.stories)

    def write(self, story: Story):
        self.stories.append(story)

    def recall(self, g: SceneGraph, target=None, k=3, wide=8):
        if not self.stories:
            return []
        kinds = sorted({kk[0] for s in self.stories for kk in s.graph.rel} | {kk[0] for kk in g.rel})
        vec = lambda c: np.array([c.get(x, 0) for x in kinds], float)
        q = vec(g.counts())
        sim = [float(vec(s.graph.counts()) @ q / max(np.linalg.norm(vec(s.graph.counts())) * np.linalg.norm(q), 1e-9))
               for s in self.stories]
        cand = np.argsort(sim)[::-1][:wide]
        out = []
        for i in cand:
            s = self.stories[i]; m = map_story(s, g, target)
            if m is not None:
                out.append((s, m, m.score * (0.5 + 0.5 * s.valence) * s.strength))
        out.sort(key=lambda x: -x[2])
        return [(s, m) for s, m, _ in out[:k]]
