# %%
"""Symplectic vs non-symplectic integration of the resonant normal form.

    H(phi1, J1) = delta J1 + alpha12 J1 J2 + alpha11 J1^2
                  + G (m J1)^(m/2) (J2 - n J1)^(n/2) cos(phi1)

To avoid the singularity at J1 = 0 the motion is integrated in the canonical
Cartesian variables

    X = sqrt(2 J1) cos(phi1),    Y = -sqrt(2 J1) sin(phi1),

with Xdot = dH/dY, Ydot = -dH/dX: the minus sign in Y makes (X, Y) a
canonical pair (X position, Y momentum), like (phi1, J1). In these variables

    H = (delta + alpha12 J2) J + alpha11 J^2 + C X A(J),
    J = (X^2 + Y^2) / 2,  C = G m^(m/2) / sqrt(2),
    A(J) = J^((m-1)/2) (J2 - n J)^(n/2).

H is not separable, so the symplectic integrator is the implicit
Gauss-Legendre Runge-Kutta method with l stages (order 2l), fixed step, stages
solved by fixed-point iteration down to machine precision. It is compared with
scipy's solve_ivp (RK45, adaptive step, not symplectic).

Plots: the orbit in the (X, Y) plane from the symplectic integrator
(same plane as 01a), and the energy error H(t) - H(0) for both
integrators.
"""

# %% Imports
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp

# %% Parameters
try:    # figures are saved next to this script
    FIG_DIR = Path(__file__).resolve().parent
except NameError:    # cells run one by one in an interactive window
    FIG_DIR = Path.cwd()
FIG_PREFIX = '01b'

RESONANCE = (1, 2)    # (m, n)
DELTA = 0.5
ALPHA_11 = 0.5
ALPHA_12 = 0.0
G = 1.0
J2 = 1.0

J1_0 = 0.05            # initial action
PHI1_0 = 0.0          # initial angle

N_STAGES = 2          # Gauss-Legendre stages (order 2 * N_STAGES)
H_STEP = 0.01         # fixed time step
T_MAX = 1000.0
STAGE_TOL = 1e-15     # tolerance of the stage fixed-point iteration
STAGE_MAX_ITER = 100

IVP_RTOL = 1e-10       # same as the old 01b; method left at the default (RK45)
IVP_ATOL = 1e-12

FIG_TAG = (f'res{RESONANCE[0]}-{RESONANCE[1]}_delta{DELTA}_a11{ALPHA_11}_a12{ALPHA_12}'
           f'_J0{J1_0}_phi0{PHI1_0}_GL{N_STAGES}_h{H_STEP}_T{T_MAX:g}')


# %% Hamiltonian in Cartesian variables
M, N = RESONANCE
C_RES = G * M ** (M / 2) / np.sqrt(2)


def amplitude(j):
    """A(J) = J^((m-1)/2) (J2 - n J)^(n/2) and its derivative dA/dJ."""
    s = J2 - N * j
    a = j ** ((M - 1) / 2) * s ** (N / 2)
    da = -N**2 / 2 * j ** ((M - 1) / 2) * s ** (N / 2 - 1)
    if M > 1:
        da = da + (M - 1) / 2 * j ** ((M - 3) / 2) * s ** (N / 2)
    return a, da


def hamiltonian(z):
    """H(X, Y); z has shape (2,) or (2, n_points)."""
    x, y = z
    j = (x**2 + y**2) / 2
    a, _ = amplitude(j)
    return (DELTA + ALPHA_12 * J2) * j + ALPHA_11 * j**2 + C_RES * x * a


def vector_field(z):
    """f(z) = (dH/dY, -dH/dX)."""
    x, y = z
    j = (x**2 + y**2) / 2
    a, da = amplitude(j)
    w = DELTA + ALPHA_12 * J2 + 2 * ALPHA_11 * j    # d(unperturbed H)/dJ
    dh_dx = w * x + C_RES * (a + x**2 * da)
    dh_dy = w * y + C_RES * x * y * da
    return np.array([dh_dy, -dh_dx])


# %% Gauss-Legendre Runge-Kutta
def gauss_legendre_tableau(n_stages, h):
    """Nodes r_i, weights w_i, abscissae c_i = h (1 + r_i) / 2 and A_ij.

    A_ij = int_0^{c_i} L_j(t) dt, with L_j the Lagrange polynomial on the c's
    (h is included in c and A, as in the convention of the notes).
    """
    r, w = leggauss(n_stages)
    c = h * (1 + r) / 2
    a = np.empty((n_stages, n_stages))
    for j in range(n_stages):
        others = np.delete(c, j)
        lj = np.poly1d(np.poly(others) / np.prod(c[j] - others))
        lj_int = lj.integ()
        a[:, j] = lj_int(c) - lj_int(0.0)
    return r, w, c, a


def integrate_gauss_legendre(f, z0, h, n_steps, n_stages=N_STAGES,
                             tol=STAGE_TOL, max_iter=STAGE_MAX_ITER):
    """Fixed-step Gauss-Legendre RK; returns the states, shape (n_steps+1, dim)."""
    _, w, _, a = gauss_legendre_tableau(n_stages, h)
    z = np.empty((n_steps + 1, len(z0)))
    z[0] = z0
    k = np.tile(f(z0), (n_stages, 1))    # initial guess of the stages
    for step in range(n_steps):
        zn = z[step]
        for _ in range(max_iter):    # k_i = f(z_n + sum_j A_ij k_j)
            k_new = np.array([f(zn + a[i] @ k) for i in range(n_stages)])
            err = np.max(np.abs(k_new - k))
            k = k_new
            if err <= tol * (1 + np.max(np.abs(k))):
                break
        z[step + 1] = zn + h / 2 * (w @ k)
    return z


# %% Integration
z0 = np.sqrt(2 * J1_0) * np.array([np.cos(PHI1_0), -np.sin(PHI1_0)])
n_steps = int(round(T_MAX / H_STEP))
t_gl = H_STEP * np.arange(n_steps + 1)

z_gl = integrate_gauss_legendre(vector_field, z0, H_STEP, n_steps)

sol = solve_ivp(lambda t, z: vector_field(z), (0.0, T_MAX), z0,
                rtol=IVP_RTOL, atol=IVP_ATOL, t_eval=t_gl)
z_ivp = sol.y.T

h0 = hamiltonian(z0)
dh_gl = hamiltonian(z_gl.T) - h0
dh_ivp = hamiltonian(z_ivp.T) - h0
print(f'H(0) = {h0:.6f}')
print(f'max |dH| Gauss-Legendre ({2 * N_STAGES}th order, h = {H_STEP}): {np.max(np.abs(dh_gl)):.3e}')
print(f'max |dH| solve_ivp (default RK45, rtol = {IVP_RTOL:g}): {np.max(np.abs(dh_ivp)):.3e}')

# %% Plot
fig, (ax_orb, ax_h) = plt.subplots(1, 2, figsize=(12, 5),
                                   gridspec_kw={'width_ratios': [1, 1.4]})

r_max = np.sqrt(2 * J2 / N)
t = np.linspace(0, 2 * np.pi, 400)
ax_orb.plot(r_max * np.cos(t), r_max * np.sin(t), 'r', lw=1.5, label='allowed circle')
ax_orb.plot(z_gl[:, 0], z_gl[:, 1], 'b', lw=0.8, label=f'Gauss-Legendre {N_STAGES} stages')
ax_orb.plot(z0[0], z0[1], 'ko', ms=4, label='initial point')
ax_orb.set_aspect('equal')
ax_orb.set_xlabel('X')
ax_orb.set_ylabel('Y')
ax_orb.set_title('Orbit (symplectic integrator)')
ax_orb.legend(loc='upper right', fontsize=8)

ax_h.plot(t_gl, dh_ivp, 'C1', lw=0.8, label=f'solve_ivp default RK45 (rtol = {IVP_RTOL:g})')
ax_h.plot(t_gl, dh_gl, 'C0', lw=0.8, label=f'Gauss-Legendre order {2 * N_STAGES} (h = {H_STEP})')
ax_h.set_xlabel('t')
ax_h.set_ylabel('H(t) - H(0)')
ax_h.set_title('Error along the orbit')
ax_h.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax_h.legend(fontsize=8)

fig.suptitle(f'Resonance (m, n) = {RESONANCE}, delta = {DELTA}, alpha11 = {ALPHA_11}, '
             f'alpha12 = {ALPHA_12}, J1(0) = {J1_0}, phi1(0) = {PHI1_0}')
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_integrator_comparison_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
