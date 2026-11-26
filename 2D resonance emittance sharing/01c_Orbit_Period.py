# %%
"""Period of the orbits of the resonant normal form vs their starting point.

    H(phi1, J1) = delta J1 + alpha12 J1 J2 + alpha11 J1^2
                  + G (m J1)^(m/2) (J2 - n J1)^(n/2) cos(phi1)

The motion is integrated in the canonical Cartesian variables

    X = sqrt(2 J1) cos(phi1),    Y = -sqrt(2 J1) sin(phi1),

(Xdot = dH/dY, Ydot = -dH/dX; the minus sign in Y makes (X, Y) a canonical
pair), with the symplectic Gauss-Legendre
Runge-Kutta integrator (fixed step, implicit, order 2 * N_STAGES), see 01b.
It is the same (X, Y) plane as in 01a.

delta is chosen so that the separatrix level is H_sep = 0, i.e. the
separatrix (coupling arc) goes through the origin and crosses the Y = 0 axis
at X = 0:

    H_sep = (alpha11 / n^2 + alpha12 / n) J2^2 + delta / n J2 = 0
    =>  delta = -(alpha11 / n + alpha12) J2.

The orbits start on the axis Y = 0 (phi1 = 0) at X = X0 > 0. The period is
the time after which the orbit crosses Y = 0 for the second time going in the
same direction as at t = 0 (crossing times located to O(h^4) by cubic Hermite
interpolation between two steps).

Plots: the orbits in the (X, Y) plane (left) and the period vs X0 (right).
"""

# %% Imports
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

# %% Parameters
try:    # figures are saved next to this script
    FIG_DIR = Path(__file__).resolve().parent
except NameError:    # cells run one by one in an interactive window
    FIG_DIR = Path.cwd()
FIG_PREFIX = '01c'

RESONANCE = (1, 2)    # (m, n)
ALPHA_11 = 0.5
ALPHA_12 = 0.0
G = 1.0
J2 = 1.0
DELTA = -(ALPHA_11 / RESONANCE[1] + ALPHA_12) * J2    # separatrix through the origin

N_ORBITS = 40         # starting points X0 on the axis Y = 0, X > 0
X0_MARGIN = 0.01      # X0 in [X0_MARGIN, r_max - X0_MARGIN]
N_ORBITS_SHOWN = 12   # orbits drawn on the left panel

N_STAGES = 2          # Gauss-Legendre stages (order 2 * N_STAGES)
H_STEP = 0.02         # fixed time step
T_ORBIT_MAX = 500.0   # integration stops if no period is found before
STAGE_TOL = 1e-15     # tolerance of the stage fixed-point iteration
STAGE_MAX_ITER = 100

N_GRID = 400          # grid for the separatrix contour

FIG_TAG = (f'res{RESONANCE[0]}-{RESONANCE[1]}_delta{DELTA}_a11{ALPHA_11}_a12{ALPHA_12}'
           f'_GL{N_STAGES}_h{H_STEP}_n{N_ORBITS}')


# %% Hamiltonian in Cartesian variables
M, N = RESONANCE
C_RES = G * M ** (M / 2) / np.sqrt(2)
R_MAX = np.sqrt(2 * J2 / N)    # radius of the allowed circle J1 = J2 / n
H_SEP = (ALPHA_11 / N**2 + ALPHA_12 / N) * J2**2 + DELTA / N * J2


def amplitude(j):
    """A(J) = J^((m-1)/2) (J2 - n J)^(n/2) and its derivative dA/dJ."""
    s = J2 - N * j
    a = j ** ((M - 1) / 2) * s ** (N / 2)
    da = -N**2 / 2 * j ** ((M - 1) / 2) * s ** (N / 2 - 1)
    if M > 1:
        da = da + (M - 1) / 2 * j ** ((M - 3) / 2) * s ** (N / 2)
    return a, da


def hamiltonian(z):
    """H(X, Y) = (delta + alpha12 J2) J + alpha11 J^2 + C X A(J)."""
    x, y = z
    j = (x**2 + y**2) / 2
    a, _ = amplitude(j)
    return (DELTA + ALPHA_12 * J2) * j + ALPHA_11 * j**2 + C_RES * x * a


def vector_field(z):
    """f(z) = (dH/dY, -dH/dX)."""
    x, y = z
    j = (x**2 + y**2) / 2
    a, da = amplitude(j)
    w = DELTA + ALPHA_12 * J2 + 2 * ALPHA_11 * j
    dh_dx = w * x + C_RES * (a + x**2 * da)
    dh_dy = w * y + C_RES * x * y * da
    return np.array([dh_dy, -dh_dx])


# %% Gauss-Legendre Runge-Kutta
def gauss_legendre_tableau(n_stages, h):
    """Weights w_i and A_ij = int_0^{c_i} L_j(t) dt, with c_i = h (1 + r_i) / 2."""
    r, w = leggauss(n_stages)
    c = h * (1 + r) / 2
    a = np.empty((n_stages, n_stages))
    for j in range(n_stages):
        others = np.delete(c, j)
        lj_int = np.poly1d(np.poly(others) / np.prod(c[j] - others)).integ()
        a[:, j] = lj_int(c) - lj_int(0.0)
    return w, a


W_GL, A_GL = gauss_legendre_tableau(N_STAGES, H_STEP)


def gauss_legendre_step(f, zn, k):
    """One step from zn; k is the initial guess of the stages (returned updated)."""
    for _ in range(STAGE_MAX_ITER):    # k_i = f(z_n + sum_j A_ij k_j)
        k_new = np.array([f(zn + A_GL[i] @ k) for i in range(N_STAGES)])
        err = np.max(np.abs(k_new - k))
        k = k_new
        if err <= STAGE_TOL * (1 + np.max(np.abs(k))):
            break
    return zn + H_STEP / 2 * (W_GL @ k), k


def hermite_root(p0, p1, dp0, dp1, h):
    """Root in [0, h] of the cubic Hermite interpolant of Y between two steps."""
    def p_interp(s):
        u = s / h
        return ((2 * u**3 - 3 * u**2 + 1) * p0 + (u**3 - 2 * u**2 + u) * h * dp0
                + (-2 * u**3 + 3 * u**2) * p1 + (u**3 - u**2) * h * dp1)
    return brentq(p_interp, 0.0, h, xtol=1e-15)


def orbit_period(x0):
    """Integrate from (X0, 0) over one period; return (period, orbit states)."""
    z = np.array([x0, 0.0])
    f0 = vector_field(z)
    if np.hypot(*f0) < 1e-12:    # fixed point: no period
        return np.nan, z[None, :]
    k = np.tile(f0, (N_STAGES, 1))
    states = [z]
    direction = np.sign(f0[1])    # sign of Ydot at t = 0
    n_crossings = 0
    for step in range(int(T_ORBIT_MAX / H_STEP)):
        z_new, k = gauss_legendre_step(vector_field, z, k)
        states.append(z_new)
        if step > 0 and np.sign(z_new[1]) != np.sign(z[1]):    # Y changes sign
            n_crossings += 1
            if n_crossings == 2:    # back to Y = 0, same direction as at t = 0
                f_old, f_new = vector_field(z), vector_field(z_new)
                assert np.sign(f_new[1]) == direction
                tau = hermite_root(z[1], z_new[1], f_old[1], f_new[1], H_STEP)
                return step * H_STEP + tau, np.array(states)
        z = z_new
    return np.nan, np.array(states)


# %% Periods
x0_values = np.linspace(X0_MARGIN, R_MAX - X0_MARGIN, N_ORBITS)
periods = np.empty(N_ORBITS)
orbits = []
for i, x0 in enumerate(x0_values):
    periods[i], states = orbit_period(x0)
    orbits.append(states)
    print(f'X0 = {x0:.4f}: T = {periods[i]:.4f}')

# special points on the axis Y = 0, X > 0
x_axis = np.linspace(1e-6, R_MAX - 1e-6, 2000)
dh_dx_axis = -np.array([vector_field(np.array([x, 0.0]))[1] for x in x_axis])
x_fixed = [brentq(lambda x: -vector_field(np.array([x, 0.0]))[1], x_axis[i], x_axis[i + 1])
           for i in np.nonzero(np.diff(np.sign(dh_dx_axis)))[0]]
print('fixed points on the axis:', ', '.join(f'{x:.4f}' for x in x_fixed))

# %% Plot
fig, (ax_orb, ax_t) = plt.subplots(1, 2, figsize=(12, 5.5),
                                   gridspec_kw={'width_ratios': [1, 1.3]})
cmap = plt.get_cmap('viridis')
colors = cmap(np.linspace(0, 1, N_ORBITS))

xy = np.linspace(-1.05 * R_MAX, 1.05 * R_MAX, N_GRID)
X, Y = np.meshgrid(xy, xy)
H_grid = hamiltonian(np.array([X, Y]))
H_grid[X**2 + Y**2 > R_MAX**2] = np.nan
ax_orb.contour(X, Y, H_grid, levels=[H_SEP], colors='k', linewidths=1.8)
ax_orb.plot([], [], 'k', lw=1.8, label='separatrix')
t = np.linspace(0, 2 * np.pi, 400)
ax_orb.plot(R_MAX * np.cos(t), R_MAX * np.sin(t), 'r', lw=1.5, label='allowed circle')
shown = np.unique(np.linspace(0, N_ORBITS - 1, N_ORBITS_SHOWN).round().astype(int))
for i in shown:
    ax_orb.plot(orbits[i][:, 0], orbits[i][:, 1], color=colors[i], lw=0.9)
    ax_orb.plot(x0_values[i], 0.0, 'o', color=colors[i], ms=3)
ax_orb.set_aspect('equal')
ax_orb.set_xlabel('X')
ax_orb.set_ylabel('Y')
ax_orb.set_title('Orbits (Gauss-Legendre), start at Y = 0, X = X0')
ax_orb.legend(loc='upper right', fontsize=8)

ax_t.plot(x0_values, periods, '-', color='0.6', lw=0.8)
ax_t.scatter(x0_values, periods, c=colors, s=18, zorder=3)
for x in x_fixed:
    ax_t.axvline(x, color='k', ls='--', lw=0.8)
ax_t.plot([], [], 'k--', lw=0.8, label='fixed point')
ax_t.set_xlabel('X0')
ax_t.set_ylabel('period T')
ax_t.set_title('Orbit period vs starting point X0')
ax_t.legend(fontsize=8)

fig.suptitle(f'Resonance (m, n) = {RESONANCE}, delta = {DELTA}, alpha11 = {ALPHA_11}, '
             f'alpha12 = {ALPHA_12}, GL {N_STAGES} stages, h = {H_STEP}')
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_orbit_period_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
