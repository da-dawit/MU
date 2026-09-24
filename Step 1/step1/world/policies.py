"""Scripted policies for calibration (ADR-E16). Operate on the reference world's state."""
from __future__ import annotations

from collections import deque
import numpy as np

from ..config import N_SIDES, N_HAZ_MAX
from .reference import DR, DC


def random_policy(rng: np.random.Generator, world=None) -> int:
    return int(rng.integers(0, 5))


def forager_policy(world, rng: np.random.Generator, rest_when_injured: bool = True) -> int:
    """BFS to the nearest food avoiding hazard cells and (softly) hazard-adjacent cells.
    Rests to heal when injured and not hungry. Random step when no food is visible."""
    G = world.G
    if rest_when_injured and float(world.d.max()) > 0.3 and float(world.e) > 0.5:
        return 0
    blocked = world.walls.copy()
    danger = np.zeros((G, G), dtype=bool)
    for i in range(N_HAZ_MAX):
        if world.haz_active[i]:
            r, c = world.haz_pos[i]
            blocked[r, c] = True
            for k in range(N_SIDES):
                rr, cc = r + DR[k], c + DC[k]
                if 0 <= rr < G and 0 <= cc < G:
                    danger[rr, cc] = True
    start = (world.ar, world.ac)
    # two-tier BFS: first avoiding danger cells, then allowing them
    for allow_danger in (False, True):
        prev = {start: None}
        dq = deque([start])
        goal = None
        while dq:
            r, c = dq.popleft()
            if world.food[r, c] and (r, c) != start:
                goal = (r, c); break
            for k in range(N_SIDES):
                rr, cc = r + DR[k], c + DC[k]
                if not (0 <= rr < G and 0 <= cc < G) or blocked[rr, cc] or (rr, cc) in prev:
                    continue
                if not allow_danger and danger[rr, cc] and not world.food[rr, cc]:
                    continue
                prev[(rr, cc)] = (r, c); dq.append((rr, cc))
        if goal is not None:
            node = goal
            while prev[node] != start:
                node = prev[node]
            dr, dc = node[0] - start[0], node[1] - start[1]
            for k in range(N_SIDES):
                if DR[k] == dr and DC[k] == dc:
                    return k + 1
    # no food reachable: random safe step
    opts = []
    for k in range(N_SIDES):
        rr, cc = start[0] + DR[k], start[1] + DC[k]
        if 0 <= rr < G and 0 <= cc < G and not blocked[rr, cc] and not danger[rr, cc]:
            opts.append(k + 1)
    return int(rng.choice(opts)) if opts else 0
