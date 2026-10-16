"""The learner's side of CausalWorld (OBS 5.84): drives CausalWorld simulators running as worker processes under their own
Python 3.8 environment (step1/external/cw_server.py), from Python 3.12 where the GPU learner lives.

  w = CWWorker({"task_generator_id": "pushing"}, {"action_mode": "end_effector_positions", "skip_frame": 10, ...})
  obs = w.reset(); obs, r, done, info = w.step(action)
  pool = CWPool(64, task, world); O = pool.reset(); O, R, D, I = pool.step(A)     # 64 simulators stepped in parallel

Set CW_PY to CausalWorld's Python (default /tmp/cw38/bin/python).
"""
from __future__ import annotations

import os, pickle, resource, subprocess
import numpy as np

try:                                                    # every worker holds pipes: lift the soft limit on open files
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _soft < _hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(_hard, 1 << 16), _hard))
except (ValueError, OSError):
    pass

CW_PY = os.environ.get("CW_PY", "/tmp/cw38/bin/python")
SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cw_server.py")
# one math thread per simulator: by default each worker starts a full OpenBLAS/OpenMP pool (64 threads on a 192-CPU
# box), and 337 workers then nearly exhaust the container's thread limit (OBS 5.90)
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


class CWError(RuntimeError):
    pass


class CWWorker:
    def __init__(self, task: dict, world: dict, log=None):
        self.p = subprocess.Popen([CW_PY, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=log if log is not None else subprocess.DEVNULL, env=ENV)
        self.call("make", {"task": task, "world": world})

    def send(self, cmd, arg=None):
        pickle.dump((cmd, arg), self.p.stdin, protocol=4); self.p.stdin.flush()

    def recv(self):
        r = pickle.load(self.p.stdout)
        if isinstance(r, tuple) and len(r) == 2 and r[0] == "error":
            raise CWError(r[1])
        return r

    def call(self, cmd, arg=None):
        self.send(cmd, arg); return self.recv()

    def reset(self):
        return np.asarray(self.call("reset"), np.float32)

    def step(self, action):
        obs, r, done, info = self.call("step", [float(x) for x in action])
        return np.asarray(obs, np.float32), r, done, info

    def intervene(self, d):
        ok, obs = self.call("intervene", d); return ok, np.asarray(obs, np.float32)

    def close(self):
        try:
            self.call("close")
        except Exception:
            pass
        for f in (self.p.stdin, self.p.stdout):                 # close the pipes too, or they leak (OBS 5.90)
            try:
                f.close()
            except Exception:
                pass
        self.p.kill(); self.p.wait()


def stack2_choose(O):
    """stacking2 (OBS 5.143): the block nearer the bottom goal (0 or 1). Layout: robot 0:28, blocks 28:45 and 45:62
    (type, size 3, position 3, orientation 4, velocity 3, spin 3), goals 62:73 (bottom) and 73:84 (type, size,
    position, orientation)."""
    d0 = np.linalg.norm(O[:, 32:35] - O[:, 66:69], axis=1); d1 = np.linalg.norm(O[:, 49:52] - O[:, 66:69], axis=1)
    return (d1 < d0).astype(np.int64)


def stack2_as_push(O, blk):
    """stacking2 seen as pushing (n, 84) -> (n, 56): the robot, block `blk` as the cube, the bottom goal as the goal.
    CausalWorld scores any block in any goal box, so one block pushed onto the bottom goal is worth 0.5; the score
    itself (info) is the task's own."""
    n = len(O); out = np.zeros((n, 56), np.float32)
    out[:, :28] = O[:, :28]
    out[:, 28:45] = O[np.arange(n)[:, None], 28 + 17 * np.asarray(blk)[:, None] + np.arange(17)]
    out[:, 45:56] = O[:, 62:73]
    return out


class CWPool:
    """N simulators stepped in parallel: every command is sent to all workers first, then every reply is collected."""

    def __init__(self, n: int, task: dict, world: dict, log=None, view=None):
        """view="stacking2": every observation returned as pushing's (stack2_as_push), the block chosen at each reset;
        view="pick_and_place": the first 56 numbers (the wall unseen)."""
        self.view, self.blk = view, np.zeros(n, np.int64)
        self.w = []
        for _ in range(n):                                      # start all processes, then make all envs
            self.w.append(object.__new__(CWWorker))
            self.w[-1].p = subprocess.Popen([CW_PY, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=log if log is not None else subprocess.DEVNULL, env=ENV)
        for w in self.w:
            w.send("make", {"task": task, "world": world})
        for w in self.w:
            w.recv()

    def __len__(self):
        return len(self.w)

    def _all(self, cmd, args):
        for w, a in zip(self.w, args):
            w.send(cmd, a)
        return [w.recv() for w in self.w]

    def _seen(self, O, idx, new=False):
        """What MU is shown of the observations of workers idx (a new episode: the block is chosen again).
        view="pick_and_place" (OBS 5.147): pushing's layout is its first 56 numbers (robot, block, goal); the wall
        (56:67, its height intervened in space A/B) stays unseen, as MU's world model has none."""
        if self.view == "pick_and_place":
            return np.ascontiguousarray(O[:, :56])
        if self.view != "stacking2":
            return O
        idx = np.asarray(list(idx), np.int64)
        if new:
            self.blk[idx] = stack2_choose(O)
        return stack2_as_push(O, self.blk[idx])

    def reset(self, idx=None):
        idx = range(len(self.w)) if idx is None else idx
        for i in idx:
            self.w[i].send("reset")
        return self._seen(np.stack([np.asarray(self.w[i].recv(), np.float32) for i in idx]), idx, new=True)

    def step(self, A, sense=False):
        """sense=True (ADR-E53): also the body's senses, as arrays (n, 9) torques, (n, 3) fingertip contact force, (n, 3)
        the part from the cube, returned as a fifth element."""
        out = self._all("step_sense" if sense else "step", [[float(x) for x in a] for a in A])
        O = self._seen(np.stack([np.asarray(o[0], np.float32) for o in out]), range(len(self.w)))
        res = (O, np.array([o[1] for o in out]), np.array([o[2] for o in out]), [o[3] for o in out])
        if not sense:
            return res
        S = {k: np.asarray([o[4][k] for o in out], np.float32) for k in ("torques", "tip_force", "tip_force_cube")}
        return res + (S,)

    def intervene(self, dicts):
        out = self._all("intervene", dicts)
        return np.array([o[0] for o in out]), self._seen(np.stack([np.asarray(o[1], np.float32) for o in out]),
                                                         range(len(self.w)))

    def intervene_subset(self, idx, dicts):
        """do_intervention on some workers only (a mid-life shift of physics, ADR-E53): returns their (ok, obs)."""
        for i, d in zip(idx, dicts):
            self.w[i].send("intervene", d)
        out = [self.w[i].recv() for i in idx]
        return np.array([o[0] for o in out]), (self._seen(np.stack([np.asarray(o[1], np.float32) for o in out]), idx)
                                                if out else None)

    def rest(self):
        """Every simulator's robot at its rest pose (where the four benchmark tasks start; cw_server "rest"): obs."""
        out = self._all("rest", [None] * len(self.w))
        return self._seen(np.stack([np.asarray(o, np.float32) for o in out]), range(len(self.w)))

    def physics_subset(self, idx, dicts):
        """Masses and frictions set directly on some workers (cw_server "physics": no feasibility check, as they change
        no geometry): returns their (ok, obs)."""
        for i, d in zip(idx, dicts):
            self.w[i].send("physics", d)
        out = [self.w[i].recv() for i in idx]
        return np.array([o[0] for o in out]), self._seen(np.stack([np.asarray(o[1], np.float32) for o in out]), idx)

    def protocol(self, bench, names, seeds):
        """Reset every simulator under a CausalWorld evaluation protocol (names[i], numpy seed seeds[i])."""
        out = self._all("protocol", [{"bench": bench, "name": n, "seed": int(s)} for n, s in zip(names, seeds)])
        return self._seen(np.stack([np.asarray(o, np.float32) for o in out]), range(len(self.w)), new=True)

    def new_goals(self, seeds):
        """Reset every simulator, then a new goal from its task's own sampler (seeds[i]); returns (ok, obs)."""
        self._all("reset", [None] * len(self.w))
        out = self._all("new_goal", [int(s) for s in seeds])
        return np.array([o[0] for o in out]), self._seen(np.stack([np.asarray(o[1], np.float32) for o in out]),
                                                         range(len(self.w)), new=True)

    def describe(self):
        """The task's observation layout from its own keys (ADR-E54): cw_objects.layout, asked of the first worker."""
        from step1.external.cw_objects import layout
        self.w[0].send("describe", None)
        robot_keys, stage_keys = self.w[0].recv()
        return layout(robot_keys, stage_keys)

    def call_all(self, cmd, args=None):
        return self._all(cmd, args if args is not None else [None] * len(self.w))

    def close(self):
        for w in self.w:
            w.close()
