# Injury has negative value without a penalty term

Dawit Chun, Claude · 2026-09-21 · concerns ADR-E15 and IDEA.md §3.5, §4.3

The claim: if injury only *removes capacity* (moves fail, energy drains faster) and the
reward never mentions damage, an optimal agent still values injury negatively, so pain
does not need a label. This note proves that for optimal values, derives the design
constraints that make the effect large enough to learn, and says what is **not** proved.

---

## Setup

State $s=(x,e,d)$: $x\in\mathcal X$ the layout and agent position, $e\in[0,1]$ energy,
$d\in[0,1]$ a *fixed* capacity-loss parameter (no healing or new injury inside this
analysis; the world's actual $d$ is per side and time-varying, see IDEA §3). Actions
$\mathcal A=\{\text{stay},\uparrow,\downarrow,\leftarrow,\rightarrow\}$. Healthy kernel
$P(x'\mid x,a)$. Injured kernel

$$P_d(\cdot\mid x,a)=(1-p(d))\,P(\cdot\mid x,a)+p(d)\,P(\cdot\mid x,\text{stay}),\qquad p(d)=p_{\text{fail}}\,d\in[0,1).$$

Energy $e'=\min\{1,\;e-\delta(1+c\,d)+\phi(x')\}$ with food $\phi\ge 0$. Death when
$e'\le0$: terminal, with drive $D=1$. Reward is drive reduction
$r=D(e)-D(e')$, $D(e)=(1-e)^2$, discount $\gamma\in(0,1)$.

**Lemma 1 (return as a convex average; proved in `02_drive_return_death_budget.md`).**
Along any trajectory with drives $D_0,D_1,\dots$ and (possibly infinite) death time $T$,
$$G=D_0-\sum_{t=1}^{T} w_t D_t,\qquad w_t=(1-\gamma)\gamma^{t-1}\ (t<T),\quad w_T=\gamma^{T-1},\qquad \sum_t w_t=1 .$$

---

## Theorem 1 (optimal value is non-increasing in capacity loss)

For $0\le d\le d'\le1$ and all $(x,e)$: $\;V^*_{d'}(x,e)\le V^*_d(x,e)$.

**Proof (coupling).** Let $\pi'$ be any policy for MDP$_{d'}$ (history-dependent and
randomized allowed). Build $\pi$ for MDP$_d$: at each step draw the intended action $a$
from $\pi'$ on the same history, then replace it by *stay* with probability
$\rho=\dfrac{p(d')-p(d)}{1-p(d)}\in[0,1)$. Under $P_d$ the realized next-$x$ law is
$$(1-p(d))\big[(1-\rho)P(\cdot\mid x,a)+\rho P(\cdot\mid x,\text{stay})\big]+p(d)P(\cdot\mid x,\text{stay})
=(1-p(d'))P(\cdot\mid x,a)+p(d')P(\cdot\mid x,\text{stay})=P_{d'}(\cdot\mid x,a).$$
So the $x$-trajectories have the same law; couple them to coincide. Along the coupled
path the drains satisfy $\delta(1+cd)\le\delta(1+cd')$, food is identical, and
$\min\{1,\cdot\}$ is monotone, so by induction $e_t\ge e'_t$, hence $D_t\le D'_t$, and the
$d$-agent dies no earlier: $T\ge T'$. By Lemma 1,
$$G-G'=\sum_{t=1}^{T'}w'_tD'_t-\sum_{t=1}^{T}w_tD_t .$$
For $t<T'$, $w_t=w'_t$ and $D_t\le D'_t$. At $t=T'$ the $d'$-agent contributes
$\gamma^{T'-1}\cdot 1$; the $d$-agent's remaining weights sum to
$\sum_{t\ge T'}w_t=\gamma^{T'-1}$ with every $D_t\le1$. Hence $G\ge G'$ pathwise and in
expectation. $\pi$ is a legal policy in MDP$_d$, so $V^*_d\ge V^\pi_d\ge V^{\pi'}_{d'}$;
take the supremum over $\pi'$. (Optimal values over all policies equal those over
Markov policies, so nothing is lost by allowing history and randomization.) $\blacksquare$

## Corollary 2 (pain is implicit)

Define $\text{pain}(x,e;d\to d')=V^*_d(x,e)-V^*_{d'}(x,e)\ge0$. A contact that raises
$d$ to $d'$ lowers the optimal post-contact value by exactly this amount, so the optimal
agent avoids the contact whenever pain exceeds whatever the contact path gains in energy.
No term of $r$ mentions $d$. This is the formal content of "we design the body, not the
feelings."

---

## Proposition 3 (pain must be large enough to learn: drift constraints)

Foraging approximation: each step the agent attempts a move; a *successful* move finds
food $f$ with probability $\lambda$ (layout- and regime-dependent). Expected energy drift
per step is
$$\mu(d)=(1-p_{\text{fail}}d)\,\lambda f-\delta(1+c\,d).$$
Design constraints:

- (i) healthy agent has positive drift: $\mu(0)=\lambda f-\delta>0$;
- (ii) full injury is lethal: $\mu(1)=(1-p_{\text{fail}})\lambda f-\delta(1+c)<0$;
- (iii) moderate injury is survivable, so the signal is graded, not all-or-nothing:
  $\mu(\tfrac12)=(1-\tfrac{p_{\text{fail}}}{2})\lambda f-\delta(1+\tfrac c2)\ge0$.

(i)–(iii) make the value gap between $d=0$ and $d=1$ of order $D_{\max}=1$ (life versus
death) while keeping intermediate injury informative.

**Worked defaults.** Take $\lambda f=2\delta$ (plentiful regime, competent forager) and
$p_{\text{fail}}=0.6$. (i) holds. (ii): $0.8<1+c$, holds for any $c\ge0$. (iii):
$2-0.6\ge1+c/2\iff c\le0.8$. Choose $c=0.5$. In the scarce regime $\lambda f<\delta$ and
even a healthy agent starves slowly, which is what makes regimes matter. **These values
are provisional until the scripted-forager calibration (ADR-E16) measures $\lambda$.**

---

## What is and is not established

**Established.** Optimal value is monotone in capacity loss (Thm 1), so avoidance is
optimal without any damage term (Cor 2). Inequalities (i)–(iii) give a concrete,
checkable region for $(p_{\text{fail}},c,\delta,f)$.

**Not established.**
1. Theorem 1 is about *optimal* values. A PPO agent's learned $V$ may not be monotone in
   $d$. Verification item (OBS §4): regress learned $V$ on $d$ at matched $(x,e)$ and test
   the sign; failure means the pain signal is too weak at the run's budget, and (i)–(iii)
   should be tightened before anything else is blamed.
2. The novel-hazard generalization prediction of ADR-E15 (capacity grounding transfers
   after one or two contacts; penalty grounding does not) is a **conjecture** about
   sample complexity: with capacity grounding the *valuation* of $\Delta d$ is already
   learned and only the association contact$\to\Delta d$ must be acquired, which is a
   one-step supervised regression; with penalty grounding the value of the new feature
   must be re-learned through temporal-difference credit assignment. It is decided by
   benchmark probe B4, not by this note.

---

## Addendum (2026-09-22, ADR-E22): movement cost makes rest a decision

With a movement-cost multiplier $m>1$ the expected energy drift depends on the *choice* to move:
$$\mu_{\text{move}}(d)=(1-p_{\text{fail}}d)\,\lambda f-m\,\delta(1+c\,d),\qquad
\mu_{\text{rest}}(d)=-\delta(1+c\,d).$$
Searching beats resting iff $(1-p_{\text{fail}}d)\lambda f>(m-1)\,\delta(1+cd)$, i.e. iff the
expected intake per step exceeds the *extra* cost of moving. Since $\lambda$ depends on the food
regime (visible) **and** $f$ on the nutrition regime (latent), the sign of this inequality is
regime-dependent, and the agent can only know it from what its recent meals were worth. That is the
belief-dependent decision the emergence criteria need.

**Calibration (v3, scripted forager, moves every step):** plentiful $\lambda f/\delta\approx3.3$,
so $\mu_{\text{move}}\approx1.3\delta>0$ (life 830–930); scarce $\lambda f/\delta\approx1.4$, so
$\mu_{\text{move}}\approx-0.6\delta<0$ (life ≈ 100, starves while foraging) while
$\mu_{\text{rest}}=-\delta$: in the scarce regime nothing is sustainable, but resting between
sightings loses less than blind searching. With poor nutrition ($f\times0.4$) even plentiful gives
$\mu_{\text{move}}\approx1.3\cdot0.4\,\lambda f... = 3.3\times0.4-2=-0.68\,\delta$: a competent
agent must notice (from meal value) that searching no longer pays. Injury: at $d=1$,
$p_{\text{fail}}=0.9$ makes $\mu_{\text{move}}\approx0.33-3=-2.7\delta$ vs $\mu_{\text{rest}}=-1.5\delta$:
resting when crippled is strictly better, and healing $h=0.05$ restores a full side in 20 steps.
Random policy life falls to ≈60 steps; this world is not survivable without state-dependent choices.
