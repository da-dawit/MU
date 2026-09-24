# The EMA bottleneck has built-in slowness, so criterion C1 must be tested on its input

Dawit Chun, Claude · 2026-09-21 · concerns ADR-E03 and IDEA.md §4.4, §7

The bottleneck is $z_t=(1-a)z_{t-1}+a\,u_t$ with $u_t=\tanh(Wh_t+c)$. Criterion C1 says an
emotion-like state should be slow. This note shows that the filter alone guarantees a
known amount of slowness, so measuring it on $z$ would be circular, and it derives the
range of $a$ that lets $z$ track regimes.

---

## Proposition 1 (autocorrelation floor of the filter)

$z_t=a\sum_{i\ge0}(1-a)^iu_{t-i}$. If $u$ is stationary with autocovariance $\gamma_u$, then
$$\gamma_z(k)=a^2\sum_{i,j\ge0}(1-a)^{i+j}\gamma_u(k+i-j).$$
If $u$ is white ($\gamma_u(m)=\sigma_u^2\mathbf 1[m=0]$), only $j=i+k$ survives and
$$\gamma_z(k)=a^2\sigma_u^2\frac{(1-a)^k}{1-(1-a)^2},\qquad \rho_z(k)=(1-a)^k .$$

**Proof.** Substitute the moving-average form into $\operatorname{Cov}(z_t,z_{t-k})$ and
collect terms; the white case is the AR(1) autocorrelation. $\blacksquare$

**Consequence.** With $a=0.1$, $\rho_z(20)=0.9^{20}\approx0.12$; with $a=0.02$ it is
$0.67$. Observing $\rho_z(k)\approx(1-a)^k$ is evidence of *nothing learned*. Any
slowness that counts as emergent must live in $u_t$, i.e. in what the GRU chose to write.

## Definition (C1, proposed; frozen in OBS §3 before the first sweep)

C1 passes for a seed iff, on $\ge10^5$ held-out steps,
$$\hat\rho_u(k^*)\ \ge\ 0.5\quad\text{and}\quad \hat\rho_u(k^*)-\hat\rho_{\text{logits}}(k^*)\ \ge\ 0.2,\qquad k^*=20,$$
with a moving-block-bootstrap 95% interval whose lower end clears the thresholds.
Equivalently $\hat\rho_z(k)>(1-a)^k+\text{margin}$. Pass overall iff $\ge4/5$ seeds pass.

---

## Proposition 2 (tracking constraint on $a$)

The filter's response to a unit step in $u$ is $1-(1-a)^t$, reaching $1-e^{-1}$ at
$t_{63}\approx1/a$. For a regime process with per-step switch probability $q$ (mean dwell
$1/q$), require the filter to settle within a tenth of a dwell: $1/a\le1/(10q)$, i.e.
$$a\ \ge\ 10q .$$
With dwell $500$: $q=0.002$ and $a\ge0.02$. The default $a=0.1$ satisfies it with margin.
An upper bound $a\le0.5$ keeps the filter smoothing step-scale jitter at all.

## Remark (where regime memory must live)

For a two-state chain with switch probability $q$ and per-step likelihood ratio
$\ell_t$, the Bayes-optimal posterior odds obey
$$o_t=\ell_t\cdot\frac{(1-q)\,o_{t-1}+q}{(1-q)+q\,o_{t-1}},$$
whose memory is of order $1/q\gg1/a$. So regime memory cannot come from the EMA; it must
be carried by the GRU state $h_t$, and therefore by $u_t$. This yields a sharper, pressure-
linked prediction: under P3 (regimes on), $\hat\rho_u$ at lags of order $1/q$ should be
elevated; under the no-regime ablation it should not. That contrast, not slowness per
se, is the C1 result worth reporting.

**Established.** Props 1–2. **Not established.** That the GRU will in fact carry regime
belief at the run's budget; that is criterion C1 under P3 versus its ablation.
