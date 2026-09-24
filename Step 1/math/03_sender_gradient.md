# The sender gradient into the child's bottleneck is a valid policy gradient

Dawit Chun, Claude · 2026-09-21 · concerns ADR-E03/E11 and IDEA.md §4.4, §4.6

`z` is trained by two paths only: the child's own PPO loss (because the actor reads
`z`) and the parent's REINFORCE loss backpropagated into the child through the parent's
log-probability. This note proves the second path is an unbiased gradient, states the
one approximation the implementation makes, and fixes the verification gate.

---

## Setup

Window $i$. The child's mode-module parameters are $\theta$. From the rollout history
$H_i$ the mode module produces per-env $z^{(b)}$; the parent reads the batch mean
$\bar z=\frac1B\sum_b z^{(b)}$ and a noised copy
$$\tilde z=\bar z_\theta(H_i)+\sigma\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I),\ \varepsilon\perp\theta .$$
The parent (parameters $\psi$) samples knobs
$\kappa\sim\pi_\psi(\cdot\mid\tilde z)=\mathcal N(\mu_\psi(\tilde z),\operatorname{diag}s^2)$,
applies them for the window, and a return $G_i$ (the level reward's return-to-go over the
generation) is realized. Let $J(\theta)=\mathbb E[G_i]$ with $H_i$ held fixed.

**Truncation, stated.** $H_i$ also depends on $\theta$ through the child's earlier
actions. That dependence is credited by the child's own PPO update on its actions. The
sender path below credits only $\kappa$'s dependence on $\theta$. Ignoring the cross
term is the same kind of truncation as ADR-008 of the old line; it is named, not hidden.

---

## Theorem 1 (unbiased sender gradient)

For any baseline $b$ that does not depend on $\kappa$,
$$\nabla_\theta J=\mathbb E\Big[(G_i-b)\,\nabla_\theta\log\pi_\psi(\kappa\mid\tilde z)\Big],
\qquad
\nabla_\theta\log\pi_\psi(\kappa\mid\tilde z)=\Big(\frac{\partial\bar z}{\partial\theta}\Big)^{\!\top}\nabla_{\tilde z}\log\pi_\psi(\kappa\mid\tilde z).$$

**Proof.** The joint density of $(\varepsilon,\kappa)$ is
$p(\varepsilon,\kappa\mid\theta)=\varphi(\varepsilon)\,\pi_\psi(\kappa\mid\bar z_\theta+\sigma\varepsilon)$,
where $\varphi$ is the standard normal density and does not depend on $\theta$. Then
$$\nabla_\theta\!\iint G\,\varphi(\varepsilon)\,\pi_\psi(\kappa\mid\tilde z)\,d\kappa\,d\varepsilon
=\iint G\,\varphi(\varepsilon)\,\pi_\psi(\kappa\mid\tilde z)\,\nabla_\theta\log\pi_\psi(\kappa\mid\tilde z)\,d\kappa\,d\varepsilon
=\mathbb E\big[G\,\nabla_\theta\log\pi_\psi(\kappa\mid\tilde z)\big],$$
by the log-derivative identity, valid because $G$ is a function of $\kappa$ (and $H_i$) but
not of $\theta$ once $\kappa$ is fixed. Since $\tilde z=\bar z_\theta+\sigma\varepsilon$ is
differentiable in $\theta$ with $\partial\tilde z/\partial\theta=\partial\bar z/\partial\theta$,
the chain rule gives the stated form. The baseline term vanishes:
$\mathbb E[b\,\nabla_\theta\log\pi]=b\,\nabla_\theta\!\int\!\pi=0$. $\blacksquare$

For the Gaussian parent,
$\nabla_{\tilde z}\log\pi_\psi(\kappa\mid\tilde z)=\big(\partial\mu_\psi/\partial\tilde z\big)^{\!\top}(\kappa-\mu_\psi(\tilde z))/s^2$.

---

## Implementation conditions (each one is a known way to get silently zero gradient)

1. **$\kappa$ must be detached.** `parent.py:174` already does this; without it
   $(\kappa-\mu)/s$ reduces to $\varepsilon'$ and the mean gets no gradient.
2. **$\mu_\psi$ must keep the graph to $\tilde z$, and $\tilde z$ must be the live
   tensor.** The current `sample()` converts its input with `torch.as_tensor(affect)`
   from a NumPy array, which severs the path. The new interface passes the tensor.
3. **$\varepsilon$ is sampled once per window and stored**; the gradient passes through
   the addition unchanged (conditioning on $\varepsilon$ is what Theorem 1 does).
4. **Scale.** $G_i$ is standardized across the generation's windows (as
   `reinforce_parent_generation` already does) and the sender loss carries a
   coefficient $\lambda_{\text{comm}}$ so the PPO path is not swamped.

---

## The one approximation: delayed application on a snapshot

PPO modifies $\theta$ **in place** between the moment $\kappa$ is sampled (window start)
and the moment $G_i$ exists (generation end). Backpropagating through a graph whose leaves
were modified in place is an error in PyTorch, and would be wrong anyway.

**Adopted.** At window start, $\bar z$ is computed by `torch.func.functional_call` on a
*snapshot* $\theta_i$ (a detached copy of the mode-module parameters, ~42k floats), and the
graph is retained. At generation end the gradient $g_i=\nabla_{\theta_i}[(G_i-b)\log\pi_\psi(\kappa\mid\tilde z)]$
is computed on the snapshot and **applied to the live** $\theta$, summed over windows and
clipped. Memory: $n_{\text{windows}}\times|\theta_{\text{mode}}|\approx15\times42\text{k}$
per generation, negligible.

**Bias statement.** $g_i$ is unbiased for $\nabla J$ at $\theta_i$, not at the live
$\theta$.

**Implemented (2026-09-21): the per-window variant.** Waiting for the generation's
returns-to-go would leave the update outside the elitist snapshots taken during the
generation, so the child's update is applied at the *next* window start with the
one-step bootstrapped advantage $A_i=R_i+\gamma_pV(\tilde z_{i+1})-V(\tilde z_i)$ from the
parent's learned baseline ($\gamma_p=0.8$; the last window of a generation uses
$A_i=R_i-V(\tilde z_i)$). Staleness is one window (10 PPO updates). The parent itself still
updates at generation end from the full returns-to-go; its backward consumes the same
retained graphs. This trades the generation-level delay for the usual critic bias of a
one-step bootstrap.

---

## Verification gate (mirrors ADR-004 of the old line; must pass before any result)

- **V1, pathwise finite-difference check.** With $\varepsilon,\kappa,H_i$ fixed, the map
  $\theta\mapsto\log\pi_\psi(\kappa\mid\tilde z(\theta))$ is deterministic and smooth.
  Compare autograd against central differences in float64 over the mode-module head
  and GRU parameters: **max relative error $<10^{-4}$ required.**
- **V2, Monte-Carlo unbiasedness on a toy.** Scalar $\theta$, $\bar z=\theta$,
  $\mu_\psi(\tilde z)=w\tilde z$, $G=-(\kappa-\kappa^*)^2$. Then
  $\mathbb E[G]=-\big((w\theta-\kappa^*)^2+w^2\sigma^2+s^2\big)$ in closed form, so
  $\nabla_\theta\mathbb E[G]=-2w(w\theta-\kappa^*)$. The estimator's mean over $10^5$
  samples must agree within its standard error.
- **V3, isolation.** A unit test asserts that the body-model loss has zero gradient
  with respect to mode-module parameters and that the sender loss has zero gradient
  with respect to the actor, so `z` is touched by exactly the two intended paths.

**Established.** Theorem 1. **Not established.** That the sender path *matters*: the
ablation "actor reads `z` but parent reads the full hidden state" (P4 off) measures it.
