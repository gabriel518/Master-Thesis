# Physics notes

## 00a_Resonance_Web.py

We study a $(m, n)$ difference resonance. The phase advances per turn $\omega_x, \omega_y$ (the tunes are $Q = \omega / 2\pi$) satisfy a $(m, n)$ difference resonance condition when

$$
m\,\omega_x - n\,\omega_y = 2\pi k, \qquad m, n \in \mathbb{N},\; k \in \mathbb{Z}.
$$

The order of the resonance is $m + n$.

**00a_Resonance_Web.py** plots the resonance web: every line $m\,\omega_x - n\,\omega_y = 2\pi k$ up to a maximum order, in the $(\omega_x, \omega_y)$ plane, darker for lower orders, together with the working point.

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

**01b_Integrator_Comparision.py** integrates one orbit with a symplectic and a non-symplectic integrator and compares the conservation of $\mathcal{H}$. $\mathcal{H}$ is not separable, so the symplectic integrator is the implicit Gauss–Legendre Runge–Kutta method (order $2\ell$ with $\ell$ stages, fixed step). It conserves exactly a modified Hamiltonian $\tilde{\mathcal{H}} = \mathcal{H} + \mathcal{O}(h^{2\ell})$, so the energy error stays bounded, while an adaptive Runge–Kutta (RK45) shows a drift. This justifies the use of the symplectic integrator for long integrations.

**01c_Orbit_Period.py** computes, with the symplectic integrator, the period of the orbits starting on the axis $Y = 0$, $X = X_0 > 0$. $\delta$ is chosen so that the coupling arc goes through the origin ($\mathcal{H}_{sep} = 0$, i.e. $\delta = -(\alpha_{11}/n + \alpha_{12}) J_2$). The period is the time of the second crossing of $Y = 0$ in the same direction as at $t = 0$. It is minimal at the elliptic fixed point and diverges when the orbit approaches the separatrix (the coupling arc or the allowed circle). This period is the fast time scale that the sweep of $\delta$ must be compared with for the crossing to be adiabatic.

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

The final distributions of $J_x$ and $J_y$ are compared with the initial ones, to measure how the emittance has been shared.

## 02b_Sharing_Adiabaticity.py

The sharing is adiabatic if the action is conserved away from the coupling arc and the jump at the crossing is the one predicted above. With a linear sweep, $\mathcal{H} = \epsilon t J_1 + \mathcal{H}_0(J_1) + G \mathcal{H}_1(\phi_1, J_1)$ with $\epsilon = 2\delta_{max}/N$ the sweep rate per turn. With the rescaled time $\bar t = G t$, the sweep only enters through $\epsilon / G^2$ (paper, Eqs. 52–54): the adiabaticity parameter, which must be small. Since $G \propto K_r$, we use $\epsilon / K_r^2$.

**02b_Sharing_Adiabaticity.py** repeats the sharing of `02a_Emittance_Sharing.py` at fixed $\delta_{max}$: varying $\delta_{max}$ would also change which part of the beam the coupling arc sweeps (a geometric effect). Three scans test whether $\epsilon / K_r^2$ is the only relevant parameter: $N$ varied at fixed $K_r$, $K_r$ varied at fixed $N$ (both should give the same curve), and $N$ and $K_r$ varied together at constant $\epsilon / K_r^2$ (the result should not change). $K_r$ also sets the amplitude detuning ($\alpha \propto K_r^2$) and, at fixed emittance, the size of the beam compared with the nonlinearity, which can break this scaling. The script plots the final $\langle J_x \rangle$, $\langle J_y \rangle$ and the figure of merit (paper, Eq. 56)

$$
P_{na} = 1 - \frac{\langle J_{x,f} \rangle - \langle J_{x,i} \rangle}{(m/n) \langle J_{y,i} \rangle - \langle J_{x,i} \rangle}
$$

as functions of $\epsilon / K_r^2$ (first two scans) or of $N$ (constant ratio). $P_{na} = 0$ for a perfect sharing and $1$ for no sharing.

$P_{na}$ only checks the mean actions. To check the whole distribution, the final actions are compared with the perfect-sharing distribution (paper, Eq. 45)

$$
\rho_f(J_x, J_y) = \frac{1}{\varepsilon_{x,f} \varepsilon_{y,f}} \exp\left( -\frac{J_x}{\varepsilon_{x,f}} - \frac{J_y}{\varepsilon_{y,f}} \right), \qquad \varepsilon_{x,f} = \frac{m}{n} \varepsilon_{y,i}, \quad \varepsilon_{y,f} = \frac{n}{m} \varepsilon_{x,i} .
$$

It factorises, so each marginal is tested against its exponential with a one-sample Kolmogorov–Smirnov test, which compares the empirical cumulative distribution with the theoretical one. The target emittances are fixed by the theory, not fitted on the sample, so the standard test applies. A small p-value rejects the perfect-sharing distribution; a large one only means that no deviation is detected with this number of particles. The p-values are plotted against $N$, against $K_r$, and against $N$ (with the corresponding $K_r$) at constant $\epsilon / K_r^2$.

## 02c_Emittance_Evolution.py

**02c_Emittance_Evolution.py** follows the beam during a single sweep, with parameters for which the sharing of `02a_Emittance_Sharing.py` is close to optimal. It plots $\langle J_x \rangle$ and $\langle J_y \rangle$ against the number of turns, together with the initial emittances and the perfect-sharing ones, to show when and how fast the exchange happens.

At each recorded turn, each marginal is also tested with the Kolmogorov–Smirnov test of `02b_Sharing_Adiabaticity.py`. Only the initial and the perfect-sharing distributions are known, so the reference is the initial exponential while $\delta > 0$ and the perfect-sharing one while $\delta < 0$. The p-values are meaningless near the crossing, but far from it they show how long the beam keeps its initial distribution and how closely it reaches the final one.
