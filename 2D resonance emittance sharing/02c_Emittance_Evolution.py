# %%
"""Evolution of the emittances during the resonance crossing.

Same tracking as 02a (4D Henon-like map, exponential initial distribution,
omega_y swept linearly from m omega_x / n + delta_max to
m omega_x / n - delta_max in N_TURNS turns), for parameters where the sharing
is close to optimal. The beam is recorded at N_SNAPSHOTS turns during the
sweep.

At each snapshot:
  - the mean actions <Jx>, <Jy> are compared with the initial emittances and
    with the perfect-sharing ones, <Jx,f> = (m/n) eps_y, <Jy,f> = (n/m) eps_x
    (Bazzani, Capoani, Giovannozzi, EPJ Plus 137:594 (2022), Eq. 46);
  - each marginal is tested with a one-sample Kolmogorov-Smirnov test against
    a theoretical exponential: the initial one, exp(-J/eps)/eps with the
    initial emittances, while delta > 0, and the perfect-sharing one (Eq. 45)
    while delta < 0. Only these two distributions are known, so the p-values
    are meaningless near the crossing (delta ~ 0); far from it they show how
    the beam leaves the initial distribution and reaches the final one.
"""

# %% Imports
from math import factorial
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kstest

# %% Parameters
try:    # figures are saved next to this script
    FIG_DIR = Path(__file__).resolve().parent
except NameError:    # cells run one by one in an interactive window
    FIG_DIR = Path.cwd()
FIG_PREFIX = '02c'
OMEGA_X = 2.602                # horizontal phase advance per turn [rad]
RESONANCE = (1, 2)             # (m, n) of m omega_x - n omega_y = 2 pi k
RESONANCE_K = 0                # integer k of the resonance condition
DELTA_MAX = 0.1                # largest distance to the resonance [rad]

ORDER_R = 2                    # multipole order r of the kick
K_R = 1.0                      # normal multipole strength K_r
J_R = 0.0                      # skew multipole strength J_r
BETA_X = 1.0
BETA_Y = 1.0

N_TURNS = int(1e6)             # omega_y is swept over the whole simulation
N_PART = int(1e4)
EPSILON_X = 1e-4               # initial emittances (mean actions)
EPSILON_Y = 1e-4
SEED = 1234

N_SNAPSHOTS = 200              # turns at which the beam is recorded
P_THRESHOLD = 0.05             # drawn on the p-value plot
P_FLOOR = 1e-4                 # bottom of the p-value axis; smaller p drawn as triangles

FIG_TAG = (f'wx{OMEGA_X}_res{RESONANCE[0]}-{RESONANCE[1]}_dmax{DELTA_MAX}'
           f'_r{ORDER_R}_K{K_R}_J{J_R}_turns{N_TURNS:.0e}_part{N_PART:.0e}'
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


# %% Theoretical distributions
m, n = RESONANCE
EPS_X_FINAL = m / n * EPSILON_Y    # perfect sharing, Eq. 46
EPS_Y_FINAL = n / m * EPSILON_X

# %% Tracking, with snapshots
rng = np.random.default_rng(SEED)
x, px, y, py = initial_distribution(N_PART, EPSILON_X, EPSILON_Y, rng)
deltas = np.linspace(DELTA_MAX, -DELTA_MAX, N_TURNS)
omegas_y = omega_y_from_resonance(OMEGA_X, RESONANCE, deltas)
snap_turns = np.unique(np.linspace(0, N_TURNS, N_SNAPSHOTS).round().astype(int))

snap_delta = np.empty(len(snap_turns))
jx_mean, jy_mean = np.empty(len(snap_turns)), np.empty(len(snap_turns))
p_x, p_y = np.empty(len(snap_turns)), np.empty(len(snap_turns))
i_snap = 0
for turn in range(N_TURNS + 1):
    if turn == snap_turns[i_snap]:    # state after `turn` turns
        jx, jy = actions(x, px, y, py)
        alive = np.isfinite(jx) & np.isfinite(jy)
        jx, jy = jx[alive], jy[alive]
        delta = deltas[min(turn, N_TURNS - 1)]    # delta of the last turn done
        eps_x_ref, eps_y_ref = ((EPSILON_X, EPSILON_Y) if delta > 0
                                else (EPS_X_FINAL, EPS_Y_FINAL))
        snap_delta[i_snap] = delta
        jx_mean[i_snap], jy_mean[i_snap] = jx.mean(), jy.mean()
        p_x[i_snap] = kstest(jx, 'expon', args=(0, eps_x_ref)).pvalue
        p_y[i_snap] = kstest(jy, 'expon', args=(0, eps_y_ref)).pvalue
        i_snap += 1
        if i_snap == len(snap_turns):
            break
    x, px, y, py = henon_step(x, px, y, py, OMEGA_X, omegas_y[turn])
    if turn % (N_TURNS // 10) == 0:
        print(f'turn {turn} / {N_TURNS}')

print(f'{alive.sum()} / {N_PART} particles survived')
print(f'final: <Jx> = {jx_mean[-1]:.3e} (target {EPS_X_FINAL:.3e}), '
      f'<Jy> = {jy_mean[-1]:.3e} (target {EPS_Y_FINAL:.3e}), '
      f'KS p-values: Jx {p_x[-1]:.2e}, Jy {p_y[-1]:.2e}')

# %% Plot
turn_cross = snap_turns[np.argmax(snap_delta <= 0)]    # first snapshot with delta <= 0
fig, (ax_j, ax_p) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

ax_j.plot(snap_turns, jx_mean, color='C0', label=r'$\langle J_x \rangle$')
ax_j.plot(snap_turns, jy_mean, color='C3', label=r'$\langle J_y \rangle$')
ax_j.axhline(EPSILON_X, color='C0', ls=':', lw=1, label=r'initial $\varepsilon_x$')
ax_j.axhline(EPSILON_Y, color='C3', ls=':', lw=1, label=r'initial $\varepsilon_y$')
ax_j.axhline(EPS_X_FINAL, color='C0', ls='--', lw=1,
             label=r'perfect sharing $(m/n)\varepsilon_y$')
ax_j.axhline(EPS_Y_FINAL, color='C3', ls='--', lw=1,
             label=r'perfect sharing $(n/m)\varepsilon_x$')
ax_j.set_ylabel('mean action')
ax_j.set_title('Mean actions')
ax_j.legend(fontsize=7)

for p, marker, color, label in [(p_x, 'o', 'C0', r'$J_x$'), (p_y, 's', 'C3', r'$J_y$')]:
    below = p < P_FLOOR    # drawn as triangles on the bottom of the axis
    ax_p.plot(snap_turns, np.where(below, np.nan, p), marker + '-', ms=2,
              color=color, label=label)
    ax_p.plot(snap_turns[below], np.full(below.sum(), P_FLOOR), 'v', ms=5, color=color,
              clip_on=False)
ax_p.plot([], [], 'v', color='0.4', label=f'p < {P_FLOOR:g}')
ax_p.axhline(P_THRESHOLD, color='0.5', ls='--', lw=0.8, label=f'p = {P_THRESHOLD}')
ax_p.set_yscale('log')
ax_p.set_ylim(P_FLOOR, 1.5)
ax_p.set_xlabel('turn')
ax_p.set_ylabel('KS p-value')
ax_p.set_title(r'KS test vs initial distribution ($\delta > 0$) '
               r'and perfect-sharing distribution ($\delta < 0$)')
ax_p.legend(fontsize=7, loc='lower left')

for ax in (ax_j, ax_p):
    ax.axvline(turn_cross, color='k', lw=0.8)
    ax.axvspan(0, turn_cross, color='0.9', zorder=0)
ax_p.text(0.02, 0.93, r'$\delta > 0$: initial reference', transform=ax_p.transAxes, fontsize=8)
ax_p.text(0.98, 0.93, r'$\delta < 0$: final reference', transform=ax_p.transAxes,
          fontsize=8, ha='right')

fig.suptitle(f'Crossing of the {RESONANCE} resonance in {N_TURNS:.0e} turns, '
             rf'$\omega_x$={OMEGA_X}, $\delta_{{max}}$={DELTA_MAX}, $K_r$={K_R}')
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_emittance_evolution_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
