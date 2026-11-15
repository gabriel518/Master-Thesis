# Physics notes

## 00a_Resonance_Web.py

We study a $(m, n)$ difference resonance. The phase advances per turn $\omega_x, \omega_y$ (the tunes are
$Q = \omega / 2\pi$) satisfy a $(m, n)$ difference resonance condition when

$$
m\,\omega_x - n\,\omega_y = 2\pi k, \qquad m, n \in \mathbb{N},\; k \in \mathbb{Z}.
$$

The order of the resonance is $m + n$.

**00a_Resonance_Web.py** plots the resonance web: every line $m\,\omega_x - n\,\omega_y = 2\pi k$ up to a maximum order, in the $(\omega_x, \omega_y)$ plane, darker for lower orders, together with the working point.

## 01a_Phase_Space_Portrait.py and 01b_phi1_Dynamics

Near the $(m, n)$ resonance, the dynamics is described by the one degree of freedom resonant Hamiltonian

$$
\mathcal{H}(\phi_1, J_1) = \delta J_1 + \alpha_{12} J_1 J_2 + \alpha_{11} J_1^2 + G (m J_1)^{\frac{m}{2}} (J_2 - n J_1)^{\frac{n}{2}} \cos\phi_1 ,
$$

where $\delta$ is the distance to the resonance, $\alpha_{11}, \alpha_{12}$ are detuning coefficients and $J_2$ is a constant of motion. The motion is restricted to $0 \le J_1 \le J_2 / n$. We take $G = J_2 = 1$.

**01a_Phase_Space_Portrait.py** plots the phase space portrait: the level curves of $\mathcal{H}$ (its orbits, since $\mathcal{H}$ is conserved) in the plane $X = \sqrt{2 J_1} \cos\phi_1$, $Y = \sqrt{2 J_1} \sin\phi_1$. It also shows the allowed circle $J_1 = J_2 / n$ (radius $\sqrt{2 J_2 / n}$) and the separatrix, which lies on the level

$$
\mathcal{H} = \left( \frac{\alpha_{11}}{n^2} + \frac{\alpha_{12}}{n} \right) J_2^2 + \frac{\delta}{n} J_2 .
$$

**01b_phi1_Dynamics.py** integrates Hamilton's equations along an orbit, for several values of $\delta$,

$$
\dot\phi_1 = \frac{\partial \mathcal{H}}{\partial J_1} = \delta + 2\alpha_{11} J_1 + \alpha_{12} J_2 + \frac{m}{2} G (m J_1)^{\frac{m}{2}-1} (J_2 - n J_1)^{\frac{n}{2}-1} \left[ m J_2 - n(m+n) J_1 \right] \cos\phi_1 ,
$$

$$
\dot J_1 = -\frac{\partial \mathcal{H}}{\partial \phi_1} = G (m J_1)^{\frac{m}{2}} (J_2 - n J_1)^{\frac{n}{2}} \sin\phi_1 ,
$$

and plots $\phi_1(t)$, taken in $[-\pi, \pi)$, and $\dot\phi_1(t)$. The idea is to show how the fast phase behaves around the resonance. Its time derivative is expected to vanish when the resonance is reached. 

