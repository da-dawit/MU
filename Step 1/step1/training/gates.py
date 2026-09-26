"""Verification gates for the sender path (math/03): V1 finite differences, V2 Monte-Carlo
unbiasedness on the toy, V3 gradient isolation. All must pass before any result is trusted."""
from __future__ import annotations

import copy
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from ..agent.parent import ParentLearned, N_KNOBS


def gate_v1_finite_difference(child, parent: ParentLearned, K: int = 4, n_coords: int = 40,
                              eps: float = 1e-5, seed: int = 0) -> dict:
    """d/dtheta log pi_parent(kappa | zbar(theta) + sigma*eps) vs central differences, float64."""
    torch.manual_seed(seed)
    mode = copy.deepcopy(child.mode).cpu().double()          # the check runs in float64 on CPU (move first: MPS has no float64)
    par = copy.deepcopy(parent).cpu().double()
    B, feat = 6, child.perception.feat
    f = torch.randn(K, B, feat, dtype=torch.float64)
    body = torch.rand(K, B, child.buf["body"].shape[-1] if child.buf is not None else 31, dtype=torch.float64)
    gut = torch.randn(K, B, 10, dtype=torch.float64) * 0.1
    h0 = torch.randn(B, mode.hidden, dtype=torch.float64) * 0.1
    z0 = torch.randn(B, mode.z_dim, dtype=torch.float64) * 0.1
    noise = torch.randn(mode.z_dim, dtype=torch.float64)
    gen_frac = 0.3
    theta0 = OrderedDict((n, p.detach().clone()) for n, p in mode.named_parameters())

    extra = torch.zeros(B, mode.extra_in, dtype=torch.float64) if getattr(mode, "extra_in", 0) else None

    def zbar(theta):
        h, z = h0, z0
        for j in range(K):
            h, z, _ = functional_call(mode, theta, (f[j], body[j], gut[j], h, z, extra))
        return z.mean(0)

    with torch.no_grad():
        mean0, _ = par.phi(zbar(theta0) + mode.noise_std * noise, gen_frac)
        std = par.log_std.exp()
        kappa = (mean0 + std * torch.randn(N_KNOBS, dtype=torch.float64)).detach()

    def logp(theta):
        mean, _ = par.phi(zbar(theta) + mode.noise_std * noise, gen_frac)
        return (-0.5 * (((kappa - mean) / std) ** 2) - par.log_std - 0.5 * np.log(2 * np.pi)).sum()

    theta = OrderedDict((n, p.clone().requires_grad_(True)) for n, p in theta0.items())
    grads = torch.autograd.grad(logp(theta), list(theta.values()))
    analytic = OrderedDict((n, g.detach()) for n, g in zip(theta.keys(), grads))
    rng = np.random.default_rng(seed)
    # test coordinates whose analytic gradient is not negligible (relative error is meaningless
    # where the gradient is ~0); the absolute error is reported for the rest
    allg = torch.cat([g.reshape(-1) for g in analytic.values()])
    thresh = float(allg.abs().median())
    cands = [(n, i) for n in analytic for i in torch.nonzero(analytic[n].reshape(-1).abs() >= thresh).reshape(-1).tolist()]
    pick = [cands[i] for i in rng.choice(len(cands), size=min(n_coords, len(cands)), replace=False)]
    errs, abs_errs = [], []
    with torch.no_grad():
        for n, flat_idx in pick:
            tp = OrderedDict((k, v.clone()) for k, v in theta0.items()); tm = OrderedDict((k, v.clone()) for k, v in theta0.items())
            tp[n].view(-1)[flat_idx] += eps; tm[n].view(-1)[flat_idx] -= eps
            fd = (logp(tp).item() - logp(tm).item()) / (2 * eps)
            an = float(analytic[n].view(-1)[flat_idx])
            errs.append(abs(an - fd) / max(abs(an) + abs(fd), 1e-12)); abs_errs.append(abs(an - fd))
    return dict(max_rel_err=float(np.max(errs)), median_rel_err=float(np.median(errs)), max_abs_err=float(np.max(abs_errs)),
                grad_median_abs=thresh, n=len(pick), passed=bool(np.max(errs) < 1e-4))


def gate_v2_monte_carlo(n: int = 200_000, seed: int = 0) -> dict:
    """Toy of math/03: theta scalar, zbar=theta, mu = w*ztilde, G = -(kappa-kappa*)^2."""
    g = torch.Generator().manual_seed(seed)
    theta, w, s, sigma, kstar = 0.7, 1.3, 0.5, 0.2, 1.0
    eps = torch.randn(n, generator=g); zt = theta + sigma * eps
    mu = w * zt
    kappa = mu + s * torch.randn(n, generator=g)
    G = -(kappa - kstar) ** 2
    score = w * (kappa - mu) / s ** 2                      # d/dtheta log pi(kappa | ztilde(theta))
    est = G * score
    mean, se = float(est.mean()), float(est.std() / np.sqrt(n))
    analytic = -2 * w * (w * theta - kstar)
    return dict(estimate=mean, stderr=se, analytic=analytic, z=(mean - analytic) / se, passed=abs(mean - analytic) < 3 * se)


def gate_v3_isolation(child, parent: ParentLearned) -> dict:
    """Body loss must not touch mode/actor; the sender log-prob must not touch actor/body/perception."""
    B = 8; dev = child.device
    planes = torch.rand(B, *child.buf["planes"].shape[2:], device=dev) if child.buf is not None else torch.rand(B, 5, 10, 10, device=dev)
    body = torch.rand(B, 31, device=dev); nb = torch.rand(B, 31, device=dev); a = torch.randint(0, 5, (B,), device=dev)
    for m in child.modules():
        m.zero_grad(set_to_none=True)
    f = child.perception(child.grounding.encode(planes, child.grounding.G_obj[:B], child.grounding.U()[:B]))
    child.body_model.loss(f, body, a, nb, torch.ones(B, device=dev)).backward()
    body_touches = dict(mode=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.mode.parameters()),
                        actor=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.actor.parameters()),
                        perception=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.perception.parameters()),
                        body_model=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.body_model.parameters()))
    for m in child.modules():
        m.zero_grad(set_to_none=True)
    zbar, theta = child.parent_input(K=4)
    _, logp, _, _ = parent.sample(zbar + child.sigma * torch.randn(zbar.shape[0]), 0.3)
    grads = torch.autograd.grad(logp, list(theta.values()), retain_graph=True, allow_unused=True)
    sender_reaches_theta = any(g is not None and g.abs().sum() > 0 for g in grads)
    logp.backward()
    sender_touches = dict(actor=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.actor.parameters()),
                          body_model=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.body_model.parameters()),
                          perception=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.perception.parameters()),
                          live_mode=any(p.grad is not None and p.grad.abs().sum() > 0 for p in child.mode.parameters()))
    passed = (not body_touches["mode"] and not body_touches["actor"] and body_touches["perception"] and body_touches["body_model"]
              and sender_reaches_theta and not any(sender_touches.values()))
    for m in child.modules():
        m.zero_grad(set_to_none=True)
    return dict(body_loss_touches=body_touches, sender_reaches_snapshot=sender_reaches_theta,
                sender_touches=sender_touches, passed=passed)
