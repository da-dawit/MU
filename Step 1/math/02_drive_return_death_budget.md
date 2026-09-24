# Drive-reduction return, death, and the budget

Dawit Chun, Claude · 2026-09-21 · concerns ADR-E14/E15 and IDEA.md §3.5–3.8

Three things had to be settled before writing the world: whether the telescoping
drive-reduction reward creates an incentive to die, how the parent should be paid when
children die, and whether dead time breaks the equal-budget comparison.

---

## Proposition 1 (return is the initial drive minus a convex average of future drive)

Let $r_t=D_t-D_{t+1}$ for $t=0,\dots,T-1$, where $T$ is the death time with terminal
$D_T=D_{\max}=1$ and **no bootstrapping at the terminal**. Then
$$G=\sum_{t=0}^{T-1}\gamma^t r_t
= D_0-\Big[(1-\gamma)\sum_{t=1}^{T-1}\gamma^{t-1}D_t+\gamma^{T-1}D_T\Big],$$
and the weights $w_t=(1-\gamma)\gamma^{t-1}$ ($t<T$), $w_T=\gamma^{T-1}$ are non-negative
and sum to one. For $T=\infty$, $w_t=(1-\gamma)\gamma^{t-1}$ and the sum is still one.

**Proof.** $\sum_{t=0}^{T-1}\gamma^tD_t-\sum_{t=0}^{T-1}\gamma^tD_{t+1}
=\sum_{t=0}^{T-1}\gamma^tD_t-\sum_{t=1}^{T}\gamma^{t-1}D_t
=D_0+\sum_{t=1}^{T-1}(\gamma^t-\gamma^{t-1})D_t-\gamma^{T-1}D_T$, and
$\gamma^t-\gamma^{t-1}=-(1-\gamma)\gamma^{t-1}$. The weights sum to
$(1-\gamma)\frac{1-\gamma^{T-1}}{1-\gamma}+\gamma^{T-1}=1$. $\blacksquare$

**Reading.** Maximizing return is minimizing a discounted convex average of future
drive. The child is paid for *keeping energy high over time*, not for any single event.

## Corollary 2 (no incentive to die)

Compare a trajectory that dies at $T$ with any continuation past $T$ that has drives
$D_t\le D_{\max}$. The death contributes $\gamma^{T-1}D_{\max}$ with weight
$\gamma^{T-1}$; any continuation spreads exactly that same total weight $\gamma^{T-1}$ over
values $\le D_{\max}$. Hence $G_{\text{continue}}\ge G_{\text{die}}$, strictly if any
continuation drive is below $D_{\max}$. Rebirth starts a **new** episode, so the
death$\to$rebirth transition never enters any return. $\blacksquare$

So the terminal drive at death *is* the death penalty; no explicit penalty is needed,
consistent with ADR-E15.

---

## Proposition 3 (the parent must be paid by level, not by rate)

`igen_ppo` pays the parent from the child's *reward rate* over a window. Under
drive-reduction rewards that ranks a dead child above a starving one.

**Counterexample.** Window of $T_w$ steps. Env A starves: $D$ rises linearly $0\to1$, so
$\sum r=-1$, rate $-1/T_w$. Env B dies at step 1 ($r_0=-1$) and is dead for $T_w-1$
steps with $r=0$: rate $-1/T_w$, *equal* to A. Env C died in the previous window and is
dead throughout: rate $0>-1/T_w$, *better* than A. A REINFORCE parent maximizing rate is
therefore rewarded for curricula that kill children early. $\blacksquare$

**Fix (adopted).** Parent window reward is the **level**
$$R_w=-\frac{1}{B\,T_w}\sum_{b,t}\tilde D_{b,t},\qquad
\tilde D=\begin{cases}D & \text{live step}\\ D_{\max} & \text{dead-time step,}\end{cases}$$
optionally plus the record bonus of `igen_ppo` METHOD_V2 §4b with level $:=R_w$. Then A
scores $-\tfrac12$, B $\approx-1$, C $=-1$: correct ranking, and a death is strictly worse
than survival at any $D<D_{\max}$.

---

## Proposition 4 (budget neutrality with dead time)

Every method steps $B$ envs for exactly $U\cdot T$ steps per generation regardless of
deaths, so the environment-step count $N=G\,U\,B\,T$ is method-independent (this is the
property `math/01_escape_monotonicity.md` Thm 2 established for the old line). Useful
transitions are $N_{\text{useful}}=N-T_{\text{dead}}\cdot\#\text{deaths}\le N$.

**Proof.** Counting; dead-time steps are stepped and masked, never skipped. $\blacksquare$

**Reading.** Deaths cost the dynasty *data* and the parent *level reward*; they do not
change the step budget, so efficiency comparisons stay equal-step by construction. The
child itself pays for death only through Prop 1/Cor 2, since its PPO batch masks dead
steps out.

---

## What is and is not established

**Established.** No suicide incentive (Cor 2); rate reward is unsafe and level reward
is safe for the parent (Prop 3); dead time preserves equal budgets (Prop 4).

**Not established.** Whether $T_{\text{dead}}=20$ makes death *costly enough* for the
parent to learn to prevent it at the run's budget. That is a calibration question
(ADR-E16): the scripted forager's death rate under each regime gives the scale.
