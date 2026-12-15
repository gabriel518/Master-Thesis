# Physics notes

## 00a_Resonance_Web.py

We study a $(m, n)$ difference resonance. The phase advances per turn $\omega_x, \omega_y$ (the tunes are $Q = \omega / 2\pi$) satisfy a $(m, n)$ difference resonance condition when

$$
m\,\omega_x - n\,\omega_y = 2\pi k, \qquad m, n \in \mathbb{N},\; k \in \mathbb{Z}.
$$

The order of the resonance is $m + n$.

**00a_Resonance_Web.py** plots the resonance web: every line $m\,\omega_x - n\,\omega_y = 2\pi k$ up to a maximum order, in the $(\omega_x, \omega_y)$ plane, darker for lower orders, together with the working point.

![Resonance web](00a_resonance_web_order8_wx2.0-3.0_wy2.0-3.0.png)

Here the difference resonances up to order 8 are drawn for $\omega_x, \omega_y \in [2, 3]$. The lines become denser as the order grows, so a working point is never far from a high-order resonance; the low orders (thick lines) are the ones to watch.

This plot was produced by [00a_Resonance_Web.py](00a_Resonance_Web.py).

## 01a_Phase_Space_Portrait.py, 01b_Integrator_Comparision.py and 01c_Orbit_Period.py

Near the $(m, n)$ resonance, the dynamics is described by the one degree of freedom resonant Hamiltonian (Bazzani, Capoani, Giovannozzi, EPJ Plus 137:594 (2022), Eq. 6)

$$
\mathcal{H}(\phi_1, J_1) = \delta J_1 + \alpha_{12} J_1 J_2 + \alpha_{11} J_1^2 + G (m J_1)^{\frac{m}{2}} (J_2 - n J_1)^{\frac{n}{2}} \cos\phi_1 ,
$$

with $J_x = m J_1$, $J_y = J_2 - n J_1$, $\phi_1 = m\phi_x - n\phi_y$. $\delta = m\omega_x - n\omega_y$ is the distance to the resonance, $\alpha_{11}, \alpha_{12}$ are detuning coefficients and $G$ is the resonance strength, the coefficient of $J_x^{m/2} J_y^{n/2} \cos(m\phi_x - n\phi_y)$ in the normal form, proportional to the multipole strength. $J_2 = J_y + n J_x / m$ is a constant of motion, and $J_y \ge 0$ restricts the motion to the allowed circle $J_1 \le J_2 / n$. With $J_1 = J_2 \tilde J_1$, the portrait only depends on $\eta = \delta / (G J_2^{(m+n-2)/2})$ (and on the rescaled detunings), so we take $G = J_2 = 1$ and vary $\delta$.

The phase space is drawn in the canonical Cartesian variables

$$
X = \sqrt{2 J_1} \cos\phi_1, \qquad Y = -\sqrt{2 J_1} \sin\phi_1 ,
$$

with $\dot X = \partial \mathcal{H} / \partial Y$, $\dot Y = -\partial \mathcal{H} / \partial X$. The minus sign makes $(X, Y)$ a canonical pair, like $(\phi_1, J_1)$; the portraits are unchanged since $\mathcal{H}$ is even in $\phi_1$. These variables also remove the singularity of the equations of motion at $J_1 = 0$ for $m = 1$.

**01a_Phase_Space_Portrait.py** plots the phase space portrait: since $\mathcal{H}$ is conserved, the orbits are its level curves. It also shows the allowed circle (radius $\sqrt{2 J_2 / n}$) and the separatrix (the coupling arc), which lies on the level of the boundary circle

$$
\mathcal{H}_{sep} = \left( \frac{\alpha_{11}}{n^2} + \frac{\alpha_{12}}{n} \right) J_2^2 + \frac{\delta}{n} J_2 .
$$

![Portrait (1, 2), delta = 0.5](01a_phase_space_portrait_res1-2_delta0.5_a110.5_a120.0.png) ![Portrait (1, 2), delta = -1](01a_phase_space_portrait_res1-2_delta-1.0_a110.5_a120.0.png)

Here the portrait of the $(1, 2)$ resonance is drawn on both sides of the resonance ($\delta = 0.5$ and $\delta = -1$, $\alpha_{11} = 0.5$). The coupling arc divides the allowed circle into two regions, each around a stable fixed point. Changing the sign of $\delta$ moves the arc from one side of the circle to the other: this is the sweep used for the emittance sharing.

![Portrait (1, 3), delta = 0.8](01a_phase_space_portrait_res1-3_delta0.8_a110.0_a120.0.png)

For a fourth-order resonance, $(1, 3)$ with $\delta = 0.8$ ($\alpha_{11} = \alpha_{12} = 0$), the topology is richer (paper, Sect. 2.4.2). There are two elliptic fixed points and one hyperbolic fixed point, close to the allowed circle on the right, where the level curves pinch. The separatrix through the hyperbolic point bounds an extra region $\hat S$: the thin crescent between these pinched level curves and the allowed circle. $\hat S$ is there but its boundary is not drawn: the black curve is the level $\mathcal{H}_{sep}$ of the allowed circle, and for $n = 3$ the hyperbolic point does not lie on that level. Inside the circle, this level is only a closed orbit around the right elliptic point. As $\delta$ decreases, $\hat S$ is pushed against the circle and becomes too thin to be seen (e.g. at $\delta = 0.1$).

These plots were produced by [01a_Phase_Space_Portrait.py](01a_Phase_Space_Portrait.py).

**01b_Integrator_Comparision.py** integrates one orbit with a symplectic and a non-symplectic integrator and compares the conservation of $\mathcal{H}$. $\mathcal{H}$ is not separable, so the symplectic integrator is the implicit Gauss–Legendre Runge–Kutta method (order $2\ell$ with $\ell$ stages, fixed step). It conserves exactly a modified Hamiltonian $\tilde{\mathcal{H}} = \mathcal{H} + \mathcal{O}(h^{2\ell})$, so the energy error stays bounded, while an adaptive Runge–Kutta (RK45) shows a drift. This justifies the use of the symplectic integrator for integrations.

![Integrator comparison](01b_integrator_comparison_res1-2_delta0.5_a110.5_a120.0_J00.05_phi00.0_GL2_h0.01_T1000.png)

Here one orbit of the $(1, 2)$ resonance ($\delta = 0.5$, $J_1(0) = 0.05$) is integrated up to $t = 1000$. With Gauss–Legendre (order 4, $h = 0.01$) the error on $\mathcal{H}$ oscillates and stays bounded. With RK45 ($\mathrm{rtol} = 10^{-10}$) it decreases linearly: a secular drift that keeps growing with time.

This plot was produced by [01b_Integrator_Comparision.py](01b_Integrator_Comparision.py).

**01c_Orbit_Period.py** computes, with the symplectic integrator, the period of the orbits starting on the axis $Y = 0$, $X = X_0 > 0$. $\delta$ is chosen so that the coupling arc goes through the origin ($\mathcal{H}_{sep} = 0$, i.e. $\delta = -(\alpha_{11}/n + \alpha_{12}) J_2$). The period is the time of the second crossing of $Y = 0$ in the same direction as at $t = 0$. It is minimal at the elliptic fixed point and diverges when the orbit approaches the separatrix (the coupling arc or the allowed circle). This period is the fast time scale that the sweep of $\delta$ must be compared with for the crossing to be adiabatic. The divergence of the period near the separatrix breaks adiabaticity, hence the conservation of $I$, for the particles passing on these orbits: this breaking is what allows the emittance exchange.

![Orbit period](01c_orbit_period_res1-2_delta-0.25_a110.5_a120.0_GL2_h0.02_n40.png)

Here 40 orbits of the $(1, 2)$ resonance ($\delta = -0.25$, $\alpha_{11} = 0.5$) start on the axis $Y = 0$. The period is minimal near the elliptic fixed point and grows when $X_0 \to 0$ (coupling arc) or $X_0 \to 1$ (allowed circle). Each orbit crosses the axis on both sides of the fixed point, so the two branches of the curve describe the same orbits.

This plot was produced by [01c_Orbit_Period.py](01c_Orbit_Period.py).

## 02a_Emittance_Sharing.py

Particles are tracked with the 4D Hénon-like map

$$
\begin{pmatrix} x' \\ p_x' \\ y' \\ p_y' \end{pmatrix} = R(\omega_x, \omega_y) \begin{pmatrix} x \\ p_x + \sqrt{\beta_x}\, \mathrm{Re}\left[ c\, z^r \right] \\ y \\ p_y - \sqrt{\beta_y}\, \mathrm{Im}\left[ c\, z^r \right] \end{pmatrix}, \qquad c = \frac{K_r + i J_r}{r!}, \quad z = \sqrt{\beta_x}\, x + i \sqrt{\beta_y}\, y ,
$$

where $R(\omega_x, \omega_y)$ rotates $(x, p_x)$ by $\omega_x$ and $(y, p_y)$ by $\omega_y$, and the kick is a multipole of order $r$.

The initial distribution is exponential in the actions, with uniform phases:

$$
\rho_i(J_x, J_y) = \frac{1}{\varepsilon_x \varepsilon_y} \exp\left( -\frac{J_x}{\varepsilon_x} - \frac{J_y}{\varepsilon_y} \right).
$$

During the tracking, $\omega_y$ is varied linearly from $m\omega_x/n + \delta_{max}$ to $m\omega_x/n - \delta_{max}$, so that the $(m, n)$ difference resonance is crossed slowly. In the Hamiltonian picture, the coupling arc sweeps the allowed circle. A particle starts on an almost circular orbit of area $2\pi J_{1,i}$, an adiabatic invariant. When the area of its region shrinks to $2\pi J_{1,i}$, it crosses the coupling arc and enters the other region with the action equal to the area of that region divided by $2\pi$, i.e. $J_{1,f} = J_2/n - J_{1,i}$. For a perfect sharing, this gives

$$
\langle J_{x,f} \rangle = \frac{m}{n} \langle J_{y,i} \rangle, \qquad \langle J_{y,f} \rangle = \frac{n}{m} \langle J_{x,i} \rangle .
$$

The final distributions of $J_x$ and $J_y$ are compared with the initial ones, to measure how the emittance has been shared. The histogram bins are chosen automatically (`numpy.histogram_bin_edges` with `bins='auto'`), shared by the initial and final histograms, up to the 99.5th percentile.

Each script of the 02 series saves its simulation in an npz file next to the figures, named with the same prefix and tag plus a hash of all the parameters, which are also stored inside (`param_<name>`). The simulation is only run if this file is missing.

![Emittance sharing](02a_emittance_sharing_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+05_ex1e-04_ey1e-04.png)

Here $10^5$ particles cross the $(1, 2)$ resonance in $10^6$ turns ($\delta_{max} = 0.1$, $K_r = 1$, $\varepsilon_x = \varepsilon_y = 10^{-4}$). The final distributions are still exponential, with mean actions (in the legend) close to the perfect-sharing values $(m/n)\varepsilon_y$ and $(n/m)\varepsilon_x$.

![Coordinates](02a_emittance_sharing_coordinates_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+05_ex1e-04_ey1e-04.png)

In the coordinates, the sharing narrows the horizontal distributions and widens the vertical ones, which stay centred and Gaussian-like.

These plots were produced by [02a_Emittance_Sharing.py](02a_Emittance_Sharing.py).

## 02b_Sharing_Adiabaticity.py

The sharing is adiabatic if the action is conserved away from the coupling arc and the jump at the crossing is the one predicted above. With a linear sweep, $\mathcal{H} = \epsilon t J_1 + \mathcal{H}_0(J_1) + G \mathcal{H}_1(\phi_1, J_1)$ with $\epsilon = 2\delta_{max}/N$ the sweep rate per turn. With the rescaled time $\bar t = G t$, the sweep only enters through $\epsilon / G^2$ (paper, Eqs. 52–54): the adiabaticity parameter, which must be small. Since $G \propto K_r$, we use $\epsilon / K_r^2$.

**02b_Sharing_Adiabaticity.py** repeats the sharing of `02a_Emittance_Sharing.py` at fixed $\delta_{max}$: varying $\delta_{max}$ would also change which part of the beam the coupling arc sweeps (a geometric effect). Three scans test whether $\epsilon / K_r^2$ is the only relevant parameter: $N$ varied at fixed $K_r$, $K_r$ varied at fixed $N$ (both should give the same curve), and $N$ and $K_r$ varied together at constant $\epsilon / K_r^2$ (the result should not change), for two values of this ratio, $2 \times 10^{-6}$ and $10^{-7}$. $K_r$ also sets the amplitude detuning ($\alpha \propto K_r^2$) and, at fixed emittance, the size of the beam compared with the nonlinearity, which can break this scaling. The script plots the final $\langle J_x \rangle$, $\langle J_y \rangle$ and the figure of merit (paper, Eq. 56)

$$
P_{na} = 1 - \frac{\langle J_{x,f} \rangle - \langle J_{x,i} \rangle}{(m/n) \langle J_{y,i} \rangle - \langle J_{x,i} \rangle}
$$

as functions of $\epsilon / K_r^2$ (first two scans) or of $N$ (constant ratio $2 \times 10^{-6}$; the scan at $10^{-7}$ is only used in the KS test below). $P_{na} = 0$ for a perfect sharing and $1$ for no sharing.

$P_{na}$ only checks the mean actions. To check the whole distribution, the final actions are compared with the perfect-sharing distribution (paper, Eq. 45)

$$
\rho_f(J_x, J_y) = \frac{1}{\varepsilon_{x,f} \varepsilon_{y,f}} \exp\left( -\frac{J_x}{\varepsilon_{x,f}} - \frac{J_y}{\varepsilon_{y,f}} \right), \qquad \varepsilon_{x,f} = \frac{m}{n} \varepsilon_{y,i}, \quad \varepsilon_{y,f} = \frac{n}{m} \varepsilon_{x,i} .
$$

It factorises, so each marginal is tested against its exponential with a one-sample Kolmogorov–Smirnov test, which compares the empirical cumulative distribution with the theoretical one. The target emittances are fixed by the theory, not fitted on the sample, so the standard test applies. A small p-value rejects the perfect-sharing distribution; a large one only means that no deviation is detected with this number of particles. The p-values of all the scans are plotted on a single panel against $\epsilon / K_r^2$, and those of the second constant-ratio scan ($\epsilon / K_r^2 = 10^{-7}$) alone against $K_r$ in a second panel below; p-values below $10^{-4}$ are drawn as triangles on the bottom axis.

![Sharing vs adiabaticity](02b_sharing_adiabaticity_wx2.602_res1-2_dmax0.1_r2_J0.0_part1e+04_ex1e-04_ey1e-04.png)

Here $\epsilon / K_r^2$ is varied in two independent ways ($\delta_{max} = 0.1$): either through the sweep speed, with $N$ from $10^3$ to $10^6$ at fixed $K_r = 1$ (N scan), or through the coupling strength, with $K_r$ from 0.01 to 10 at fixed $N = 10^5$ (K_r scan). Plotted against $\epsilon / K_r^2$, the N scan and the K_r scan fall on the same curve, so $\epsilon / K_r^2$ is indeed the relevant parameter as long as $K_r$ is not too large. $P_{na}$ is close to 0 for small $\epsilon / K_r^2$ and grows towards 1 for large ones, where the sweep is too fast for the particles to follow the coupling arc. For the largest $K_r$ the sharing degrades again although $\epsilon / K_r^2$ is small: the hypotheses of the model no longer hold (see the KS test below).

![Constant ratio](02b_sharing_adiabaticity_const_ratio2e-06_wx2.602_res1-2_dmax0.1_r2_J0.0_part1e+04_ex1e-04_ey1e-04.png)

Here $N$ (from $10^4$ to $10^6$) and $K_r$ (from 3.16 to 0.32) are varied together at constant $\epsilon / K_r^2 = 2 \times 10^{-6}$. The final actions and $P_{na}$ barely change: the result only depends on the ratio, over two decades of $N$. This holds for these moderate values of $K_r$ only (see the KS test below).

![KS p-values](02b_sharing_adiabaticity_ks_wx2.602_res1-2_dmax0.1_r2_J0.0_part1e+04_ex1e-04_ey1e-04.png)

The KS test gives the same picture for the whole distribution. The perfect-sharing distribution is rejected for large $\epsilon / K_r^2$ (fast sweep) and is no longer rejected ($p > 0.05$) for small ones, except at the largest $K_r$, where the KS test detects the deviation discussed above. At constant $\epsilon / K_r^2 = 2 \times 10^{-6}$ ($K_r$ from 0.32 to 3.16), all p-values stay above 0.05, but the one of $J_x$ decreases steadily with $K_r$, from 0.22 to 0.06. At constant $\epsilon / K_r^2 = 10^{-7}$ ($K_r$ from 1.4 to 14, bottom panel), the sweep is more adiabatic, yet the perfect-sharing distribution is rejected at large $K_r$: for $J_x$ the p-value goes from 0.58 at $K_r = 1.4$ to $3 \times 10^{-3}$ at $K_r = 8.2$ and $7 \times 10^{-19}$ at $K_r = 14$ (where 9 particles out of $10^4$ are lost and excluded from the test). The p-values also depend on the sample drawn at the start (same particles in every case), so their exact values should not be over-interpreted.

This bottom panel shows that $\epsilon / K_r^2$ is not the only relevant parameter: at large $K_r$, the hypotheses of our model break down, for two reasons.

1. A large $K_r$ perturbs the motion from the very beginning of the sweep. At fixed $\delta_{max}$, the beam neither starts nor ends far from the perturbation, whereas the model assumes unperturbed motion (linear actions conserved) on both sides of the crossing. This is shown turn by turn in the large $K_r$ part of `02c_Emittance_Evolution.py`.
2. At large $K_r$, other nearby resonances can also capture particles.

The resonant Hamiltonian assumes a single resonance, so under these conditions its form is not suitable and it cannot be used to describe the crossing.

To map the whole parameter space, $P_{na}$ is also computed on a grid of 33 values of $N$ ($10^3$ to $10^5$) and 49 values of $K_r$ ($0.01$ to $10$), with $10^4$ particles per case.

![P_na map](02b_sharing_adiabaticity_pna_map_wx2.602_res1-2_dmax0.1_r2_J0.0_part1e+04_ex1e-04_ey1e-04.png)

The colormap shows $P_{na}$ in the $(N, K_r)$ plane, with the level sets of $P_{na}$ (red) and the lines of constant $\epsilon / K_r^2$ (dashed white). The two families of lines are roughly parallel, except at the largest $K_r$, where the level set $P_{na} = 0.05$ becomes almost horizontal.

These plots were produced by [02b_Sharing_Adiabaticity.py](02b_Sharing_Adiabaticity.py).

## 02c_Emittance_Evolution.py

**02c_Emittance_Evolution.py** follows the beam during a single sweep, for two values of $K_r$: first $K_r = 1$, for which the sharing of `02a_Emittance_Sharing.py` is close to optimal, then $K_r = 10$, for which the model breaks down (see `02b_Sharing_Adiabaticity.py`).

![Emittance evolution](02c_emittance_evolution_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

Here the beam crosses the $(1, 2)$ resonance in $10^6$ turns ($\delta_{max} = 0.1$, $K_r = 1$). $\langle J_x \rangle$ and $\langle J_y \rangle$ are plotted against the number of turns, with the initial emittances and the perfect-sharing ones. The mean actions keep their initial values far before the crossing, exchange mostly around $\delta = 0$, and reach the perfect-sharing values well before the end of the sweep.

At each recorded turn, each marginal is also tested with the Kolmogorov–Smirnov test of `02b_Sharing_Adiabaticity.py`.

![KS evolution](02c_emittance_evolution_ks_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

In the top panel, only the initial and the perfect-sharing distributions are known, so the reference is the initial exponential while $\delta > 0$ and the perfect-sharing one while $\delta < 0$. In the bottom panel, the reference is the exponential whose mean is the empirical mean $\langle J \rangle$ of the sample at that turn: it tests whether the distribution stays exponential during the exchange. This test is biased, since the mean of the target distribution is estimated from the data (p-values too large). p-values below $10^{-4}$ are drawn as triangles on the bottom axis. The top panel is large before the crossing, very small around it (no valid reference), then back above 0.05 after it. In the bottom panel, the distribution leaves the exponential family only in a short interval around $\delta = 0$.

![Crossing](02c_emittance_evolution_crossing_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

The top panel shows the correlation between $J_x$ and $J_y$ at $\delta = 0$: the particles are sorted by increasing $J_x$ and split into 10 groups of equal population, and the mean $J_y$ of each group is plotted against its mean $J_x$, with the error on the mean. Without correlation, the points would stay on the dashed line ($\langle J_y \rangle$ of all the particles); here the mean $J_y$ increases by about 45% from the first group to the last. The bottom panel shows the correlation coefficient between $J_x$ and $J_y$,

$$
r = \frac{\langle (J_x - \langle J_x \rangle)(J_y - \langle J_y \rangle) \rangle}{\sigma_{J_x} \sigma_{J_y}} ,
$$

against the number of turns. It is zero before and after the crossing (the distributions factorise) and becomes positive during the exchange ($r$ peaks at about 0.12 just before $\delta = 0$ and is about 0.10 at $\delta = 0$, well above the statistical noise $\sim 1/\sqrt{N_{part}} \approx 0.01$). The correlation is weak ($r^2 \approx 1\%$ of the variance) and comes mostly from the particles in the tails.

![KS and correlation](02c_emittance_evolution_ks_corr_wx2.602_res1-2_dmax0.1_r2_K1.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

The p-values against the initial ($\delta > 0$) and perfect-sharing ($\delta < 0$) exponentials (left axis) and the correlation (right axis) are superposed in the top panel. Both change in the same interval around $\delta = 0$: the p-values drop when the correlation rises, and recover as it decreases after the crossing. The bottom panel superposes the same p-values and the biased ones, against the exponential of mean $\langle J \rangle$. Away from the crossing the two tests agree; around it the biased p-values stay low for a shorter time, mostly just before $\delta = 0$, and are back above 0.05 right at $\delta = 0$. Part of the rejection by the first test therefore comes only from the change of the mean actions, while the shape departs from an exponential for a shorter time.

### Large $K_r$

The same four plots are repeated with $K_r = 10$ (`K_R = 10.0` in the script), everything else being the same.

![Emittance evolution, large K_r](02c_emittance_evolution_wx2.602_res1-2_dmax0.1_r2_K10.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

The exchange is spread over most of the sweep instead of being localised around $\delta = 0$. $\langle J_y \rangle$ already jumps by about 7% at the very beginning, and the final values miss the perfect-sharing ones ($\langle J_x \rangle$ is 10% too high, $\langle J_y \rangle$ 3% too low).

![KS evolution, large K_r](02c_emittance_evolution_ks_wx2.602_res1-2_dmax0.1_r2_K10.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

The p-values against the initial distribution drop from the first recorded turns, at $\delta \approx \delta_{max}$, and those against the perfect-sharing one have not recovered at the end of the sweep (final values: $3 \times 10^{-5}$ for $J_x$, $0.03$ for $J_y$). Against the exponential of mean $\langle J \rangle$ (bottom panel), $J_y$ is rejected almost from the start until the crossing, and the p-values of $J_x$ fluctuate around 0.05 after it: the shape itself is perturbed, not only the mean actions.

![Crossing, large K_r](02c_emittance_evolution_crossing_wx2.602_res1-2_dmax0.1_r2_K10.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

The correlation at $\delta = 0$ is similar to the one for $K_r = 1$, but it is no longer a peak: it rises long before the crossing and is still about 0.09 at the end. The final actions are therefore not independent, contrary to the perfect-sharing distribution.

![KS and correlation, large K_r](02c_emittance_evolution_ks_corr_wx2.602_res1-2_dmax0.1_r2_K10.0_J0.0_turns1e+06_part1e+04_ex1e-04_ey1e-04.png)

There is no unperturbed interval before or after the crossing, neither for the p-values nor for the correlation. This illustrates the first reason given for `02b_Sharing_Adiabaticity.py`: at large $K_r$ the beam neither starts nor ends far from the perturbation.

These plots were produced by [02c_Emittance_Evolution.py](02c_Emittance_Evolution.py).
