"""MU-Bench FROM PIXELS (OBS 5.76; ADR-E49: neural senses that learn slowly, one-shot memory writing over them).

Every agent normally receives an object's looks as 8 given numbers (shape, colour, size). In vision mode the task's own
MuJoCo scene is rendered from a fixed camera before the object is touched, and a small neural encoder turns the image into
an 8-number embedding that replaces the given looks for EVERY agent (MU and the RL baselines alike). Nothing else changes:
the physics, the felt signals and the scoring are the benchmark's own.

The encoder is a convolutional autoencoder trained once per task, before any agent lives, on renders of objects from the
task's ordinary (development) families only — a visual system that grew up on ordinary things. It is never trained on
outcomes, never on the never-seen families, and is frozen for every agent and seed. Its latent is standardized and scaled
so that its mean pairwise distance on the training objects equals that of the given looks (so MU's similarity kernel keeps
its scale; no outcome is used).

  train:  python -m step1.mubench.vision TASK [N_IMAGES] [EPOCHS]     -> step1/mubench/vision_models/<task>.pt
  use:    run_mubench.py --vision ...                                 (ENV_CLS is wrapped by `vision_env`)
"""
from __future__ import annotations

import os
import numpy as np
import mujoco

SIZE = 64
# per task: the object's geom drawn round for the camera only (its physics shape is a box), and the camera
# (lookat, distance, azimuth, elevation) framing the object before it is touched
ROUND_GEOM = {"grasp": "objg", "push": "puckg"}
CAMERA = {"grasp": ((0.0, 0.0, 0.46), 0.30, 135, -25), "push": ((0.0, 0.0, 0.425), 0.26, 135, -32),
          "twist": ((0.0, 0.0, 0.47), 0.30, 120, -30), "press": ((0.0, 0.0, 0.425), 0.16, 125, -38),
          "drawer": ((-0.02, 0.0, 0.50), 0.62, 0, -15)}
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_models")


class Camera:
    """Renders the object in its scene, as it is before it is touched."""

    def __init__(self, task, env):
        self.task, self.env = task, env
        m = env.model
        m.vis.headlight.active = 1                                   # visual only: physics is untouched
        m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = 0.55; m.vis.headlight.specular[:] = 0.1
        self.renderer = mujoco.Renderer(m, height=SIZE, width=SIZE)
        look, dist, az, el = CAMERA[task]
        self.cam = mujoco.MjvCamera(); self.cam.lookat[:] = look
        self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az, el
        self.gr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, ROUND_GEOM[task]) if task in ROUND_GEOM else -1

    def image(self, obj):
        """HxWx3 uint8 of the scene right after env.reset(obj)."""
        m, d = self.env.model, self.env.data
        saved = None
        if self.gr >= 0 and obj.shape == 1:                          # drawn as the cylinder it looks like
            saved = (int(m.geom_type[self.gr]), m.geom_size[self.gr].copy())
            m.geom_type[self.gr] = mujoco.mjtGeom.mjGEOM_CYLINDER
            m.geom_size[self.gr] = (float(obj.size[0]), float(m.geom_size[self.gr][2]), 0.0)
        try:
            mujoco.mj_forward(m, d)
            self.renderer.update_scene(d, camera=self.cam)
            return self.renderer.render().copy()
        finally:
            if saved is not None:
                m.geom_type[self.gr], m.geom_size[self.gr] = saved


# ---------------------------------------------------------------------------------------------------- the neural sense
def _net(latent=8):
    import torch.nn as nn
    enc = nn.Sequential(nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
                        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(64 * 4 * 4, latent))
    dec = nn.Sequential(nn.Linear(latent, 64 * 4 * 4), nn.ReLU(), nn.Unflatten(1, (64, 4, 4)),
                        nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid())
    return enc, dec


def training_images(task, n, seed=0):
    """Renders of n objects from the task's ORDINARY families (never the never-seen ones), with their given looks."""
    from .tasks import get_task
    from .env import sample_object
    T = get_task(task, "v2"); env = T.env(seed); cam = Camera(task, env); rng = np.random.default_rng(seed)
    imgs, apps = [], []
    for i in rng.integers(0, len(T.families), n):
        o = sample_object(T.families[i], rng); apps.append(np.asarray(env.reset(o), float)); imgs.append(cam.image(o))
    cam.renderer.close()
    return np.stack(imgs), np.stack(apps)


def train(task, n=2000, epochs=40, seed=0, out=None, log=print):
    """Train the task's encoder (an autoencoder: reconstruct the render through 8 numbers) and save it with the
    standardization and the scale that matches the given looks' mean pairwise distance. Deterministic (one thread)."""
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1)
    imgs, apps = training_images(task, n, seed)
    X = torch.as_tensor(imgs, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    enc, dec = _net(); opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g); tot = 0.0
        for i in range(0, len(X), 64):
            xb = X[perm[i:i + 64]]
            loss = ((dec(enc(xb)) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(xb)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"[vision {task}] epoch {ep} reconstruction MSE {tot / len(X):.5f}")
    with torch.no_grad():
        Z = enc(X).numpy()
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    U = (Z - mu) / sd
    pd = lambda A: float(np.mean(np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1))))
    k = min(len(U), 400)
    scale = pd(apps[:k]) / pd(U[:k])
    out = out or os.path.join(MODEL_DIR, f"{task}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(dict(enc=enc.state_dict(), mu=mu, sd=sd, scale=scale, n=n, epochs=epochs, seed=seed,
                    mse=tot / len(X)), out)
    log(f"[vision {task}] saved {out} (scale {scale:.3f})")
    return out


_ENC = {}


def encoder(task, path=None):
    """The frozen sense: image -> 8 numbers (standardized, scaled to the given looks' spread)."""
    import torch
    path = path or os.path.join(MODEL_DIR, f"{task}.pt")
    if path not in _ENC:
        ck = torch.load(path, weights_only=False); enc, _ = _net(); enc.load_state_dict(ck["enc"]); enc.eval()
        mu, sd, sc = ck["mu"], ck["sd"], ck["scale"]

        def f(img):
            with torch.no_grad():
                z = enc(torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0)[0].numpy()
            return (sc * (z - mu) / sd).astype(float)
        _ENC[path] = f
    return _ENC[path]


def vision_env(task, base_cls, path=None):
    """The task's environment, but reset(obj) returns what the frozen sense makes of the object's image."""
    class VisionEnv(base_cls):
        def __init__(self, seed=0):
            super().__init__(seed)
            self._cam = Camera(task, self); self._sense = encoder(task, path); self._last = (None, None)

        def reset(self, obj):
            super().reset(obj)
            if self._last[0] is not obj:                         # once per object (the runner resets before each attempt)
                self._last = (obj, self._sense(self._cam.image(obj)))
            return self._last[1]
    VisionEnv.__name__ = base_cls.__name__ + "Vision"
    return VisionEnv


if __name__ == "__main__":
    import sys
    t = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; e = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    out = sys.argv[4] if len(sys.argv) > 4 else None
    train(t, n, e, out=out)
