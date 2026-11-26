# %%
"""Emittance sharing vs the adiabaticity parameter epsilon / K_r^2.

Same tracking as 02a (4D Henon-like map, exponential initial distribution,
omega_y swept linearly from m omega_x / n + delta_max to
m omega_x / n - delta_max), repeated for several numbers of turns N of the
sweep. delta_max is kept fixed, so that the geometry of the sweep (which part
of the beam the coupling arc crosses, kappa_geom, Eq. 51 of the paper) is the
same in every case and only the sweep speed changes. The same initial
particles are used for every N.

Adiabaticity parameter (Bazzani, Capoani, Giovannozzi, EPJ Plus 137:594
(2022), Eqs. 52-54): with H = eps t J1 + H0(J1) + G H1(phi1, J1) and the time
rescaling t' = G t, the sweep only enters through eps / G^2, where

    eps = 2 delta_max / N    (sweep rate of delta, per turn).

G is proportional to the multipole strength K_r, so the ratio is computed as
eps / K_r^2. The exchange is adiabatic when this ratio is small.

Figure of merit (Eq. 56 of the paper):

    P_na = 1 - (<Jx,f> - <Jx,i>) / ((m/n) <Jy,i> - <Jx,i>),

0 for a perfect sharing, 1 for no sharing. The theoretical final values for a
perfect sharing are <Jx,f> = (m/n) <Jy,i> and <Jy,f> = (n/m) <Jx,i> (Eq. 46).
"""

# %% Imports
from math import factorial
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# %% Parameters
try:    # figures are saved next to this script
    FIG_DIR = Path(__file__).resolve().parent
except NameError:    # cells run one by one in an interactive window
    FIG_DIR = Path.cwd()
FIG_PREFIX = '02b'
OMEGA_X = 2.602                # horizontal phase advance per turn [rad]
RESONANCE = (1, 2)             # (m, n) of m omega_x - n omega_y = 2 pi k
RESONANCE_K = 0                # integer k of the resonance condition
DELTA_MAX = 0.1                # largest distance to the resonance [rad], fixed

ORDER_R = 2                    # multipole order r of the kick
K_R = 1.0                      # normal multipole strength K_r
J_R = 0.0                      # skew multipole strength J_r
BETA_X = 1.0
BETA_Y = 1.0

N_TURNS_VALUES = [int(1e3), int(3e3), int(1e4), int(3e4), int(1e5), int(3e5), int(1e6)]
N_PART = int(1e4)              # particles per number of turns
EPSILON_X = 1e-4               # initial emittances (mean actions)
EPSILON_Y = 1e-4
SEED = 123

FIG_TAG = (f'wx{OMEGA_X}_res{RESONANCE[0]}-{RESONANCE[1]}_dmax{DELTA_MAX}'
           f'_r{ORDER_R}_K{K_R}_J{J_R}'
           f'_turns{min(N_TURNS_VALUES):.0e}-{max(N_TURNS_VALUES):.0e}_part{N_PART:.0e}'
           f'_ex{EPSILON_X:.0e}_ey{EPSILON_Y:.0e}')


# %% Functions (same as 02a)
def omega_y_from_resonance(omega_x, resonance, delta, k=RESONANCE_K):
    """omega_y at a distance delta from m omega_x - n omega_y = 2 pi k."""
    m, n = resonance
    return (m * omega_x - 2 * np.pi * k) / n + delta


def henon_step(x, px, y, py, omega_x, omega_y,
               order=ORDER_R, k_r=K_R, j_r=J_R, beta_x=BETA_X, beta_y=BETA_Y):
    """One turn of the map for every particle at once (numpy arrays).

    The multipole kick is applied first, then the rotation in each plane.
    omega_x and omega_y may be scalars or arrays broadcastable to x.
    """
    sbx, sby = np.sqrt(beta_x), np.sqrt(beta_y)
    kick = (k_r + 1j * j_r) / factorial(order) * (sbx * x + 1j * sby * y) ** order
    px = px + sbx * kick.real
    py = py - sby * kick.imag

    cx, sx = np.cos(omega_x), np.sin(omega_x)
    cy, sy = np.cos(omega_y), np.sin(omega_y)
    x, px = cx * x + sx * px, -sx * x + cx * px
    y, py = cy * y + sy * py, -sy * y + cy * py
    return x, px, y, py


def initial_distribution(n_part, eps_x, eps_y, rng):
    """rho(Jx, Jy) = exp(-Jx/eps_x - Jy/eps_y) / (eps_x eps_y), uniform phases."""
    jx = rng.exponential(eps_x, n_part)
    jy = rng.exponential(eps_y, n_part)
    phx = rng.uniform(0, 2 * np.pi, n_part)
    phy = rng.uniform(0, 2 * np.pi, n_part)
    x, px = np.sqrt(2 * jx) * np.cos(phx), -np.sqrt(2 * jx) * np.sin(phx)
    y, py = np.sqrt(2 * jy) * np.cos(phy), -np.sqrt(2 * jy) * np.sin(phy)
    return x, px, y, py


def actions(x, px, y, py):
    return (x**2 + px**2) / 2, (y**2 + py**2) / 2


def p_na(jx_i, jy_i, jx_f, resonance=RESONANCE):
    """P_na = 1 - (<Jx,f> - <Jx,i>) / ((m/n) <Jy,i> - <Jx,i>)."""
    m, n = resonance
    return 1 - (jx_f - jx_i) / (m / n * jy_i - jx_i)


# %% Initial distribution, copied once per number of turns
# Cases sorted by decreasing N: the cases still sweeping at a given turn are
# then the first ones, and the finished ones are simply no longer tracked.
n_turns = np.sort(np.array(N_TURNS_VALUES))[::-1]
n_cases = len(n_turns)
rng = np.random.default_rng(SEED)
coords = initial_distribution(N_PART, EPSILON_X, EPSILON_Y, rng)
jx0, jy0 = actions(*coords)
x, px, y, py = (np.tile(c, n_cases) for c in coords)    # case c: [c*N_PART, (c+1)*N_PART)
n_turns_of_particle = np.repeat(n_turns, N_PART)

# %% Tracking: in case c, delta goes linearly from +delta_max to -delta_max in n_turns[c] turns
omega_y_res = omega_y_from_resonance(OMEGA_X, RESONANCE, 0.0)
jx = np.empty((n_cases, N_PART))
jy = np.empty((n_cases, N_PART))
n_active = n_cases
for turn in range(n_turns[0]):
    sl = slice(0, n_active * N_PART)
    n_c = n_turns_of_particle[sl]
    delta = DELTA_MAX * (1 - 2 * turn / (n_c - 1))    # same law as np.linspace(+dmax, -dmax, N)
    x[sl], px[sl], y[sl], py[sl] = henon_step(x[sl], px[sl], y[sl], py[sl], OMEGA_X,
                                              omega_y_res + delta)
    while n_active > 0 and turn == n_turns[n_active - 1] - 1:    # end of the sweep of a case
        c = n_active - 1
        part = slice(c * N_PART, (c + 1) * N_PART)
        jx[c], jy[c] = actions(x[part], px[part], y[part], py[part])
        print(f'N = {n_turns[c]:.0e} done')
        n_active -= 1

# %% Results per number of turns
m, n = RESONANCE
ratio = 2 * DELTA_MAX / n_turns / K_R**2    # eps / K_r^2
jx_i, jy_i = jx0.mean(), jy0.mean()
jx_f = np.empty(n_cases)
jy_f = np.empty(n_cases)
for c in range(n_cases):
    alive = np.isfinite(jx[c]) & np.isfinite(jy[c])
    jx_f[c], jy_f[c] = jx[c, alive].mean(), jy[c, alive].mean()
    if not alive.all():
        print(f'N = {n_turns[c]:.0e}: {N_PART - alive.sum()} particles lost')
pna = p_na(jx_i, jy_i, jx_f)
for c in range(n_cases):
    print(f'N = {n_turns[c]:.0e}, eps/K^2 = {ratio[c]:.2e}: '
          f'<Jx,f> = {jx_f[c]:.3e}, <Jy,f> = {jy_f[c]:.3e}, P_na = {pna[c]:.3f}')

# %% Plot
fig, (ax_j, ax_p) = plt.subplots(1, 2, figsize=(12, 4.8))
xlabel = r'$\epsilon / K_r^2 = 2\delta_{max} / (N K_r^2)$'

ax_j.plot(ratio, jx_f, 'o-', color='C0', label=r'$\langle J_x \rangle$ final')
ax_j.plot(ratio, jy_f, 's-', color='C3', label=r'$\langle J_y \rangle$ final')
ax_j.axhline(m / n * jy_i, color='C0', ls='--', lw=1,
             label=r'perfect sharing $(m/n)\langle J_{y,i} \rangle$')
ax_j.axhline(n / m * jx_i, color='C3', ls='--', lw=1,
             label=r'perfect sharing $(n/m)\langle J_{x,i} \rangle$')
ax_j.axhline(jx_i, color='C0', ls=':', lw=1, label=r'initial $\langle J_x \rangle$')
ax_j.axhline(jy_i, color='C3', ls=':', lw=1, label=r'initial $\langle J_y \rangle$')
ax_j.set_xscale('log')
ax_j.set_xlabel(xlabel)
ax_j.set_ylabel('mean action')
ax_j.set_title('Final mean actions')
ax_j.legend(fontsize=7)

ax_p.plot(ratio, pna, 'o-', color='k')
ax_p.axhline(0, color='0.6', lw=0.8)
ax_p.set_xscale('log')
ax_p.set_xlabel(xlabel)
ax_p.set_ylabel(r'$P_{na}$')
ax_p.set_title(r'Figure of merit $P_{na}$ (0: perfect sharing, 1: none)')
for c in range(n_cases):    # number of turns of each point
    ax_p.annotate(f'N={n_turns[c]:.0e}', (ratio[c], pna[c]), textcoords='offset points',
                  xytext=(4, 4), fontsize=7)

fig.suptitle(f'Crossing of the {RESONANCE} resonance, '
             rf'$\omega_x$={OMEGA_X}, $\delta_{{max}}$={DELTA_MAX}, $K_r$={K_R}')
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_sharing_adiabaticity_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
