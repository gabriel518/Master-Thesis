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
    three exponentials exp(-J/eps)/eps: the expected initial one (initial
    emittances), the expected final one (perfect sharing, Eq. 45), and the one
    whose mean is the empirical mean <J> of the snapshot. The last test only
    checks the exponential shape; it is biased, since the mean of the target
    distribution is estimated from the data;
  - the correlation between Jx and Jy over the particles,
    r = cov(Jx, Jy) / (std(Jx) std(Jy)), is computed. It is 0 for the initial
    (factorised) distribution and for the perfect-sharing one (Eq. 45).
The actions (Jx, Jy) of every particle are also saved at the resonance
crossing (delta = 0, after N_TURNS // 2 turns).
"""

# %% Imports
import hashlib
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

# Simulation saved next to the figures; only simulated if this file is missing
PARAMS = dict(OMEGA_X=OMEGA_X, RESONANCE=RESONANCE, RESONANCE_K=RESONANCE_K,
              DELTA_MAX=DELTA_MAX, ORDER_R=ORDER_R, K_R=K_R, J_R=J_R,
              BETA_X=BETA_X, BETA_Y=BETA_Y, N_TURNS=N_TURNS, N_PART=N_PART,
              EPSILON_X=EPSILON_X, EPSILON_Y=EPSILON_Y, SEED=SEED, N_SNAPSHOTS=N_SNAPSHOTS)
# the hash covers every parameter, so a different set of parameters never
# gives the same file name (FIG_TAG alone does not contain all of them)
PARAMS_HASH = hashlib.sha1(repr(sorted(PARAMS.items())).encode()).hexdigest()[:8]
SIM_FILE = FIG_DIR / f'{FIG_PREFIX}_simulation_{FIG_TAG}_{PARAMS_HASH}.npz'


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


def load_simulation(path, params):
    """Load the saved simulation if it exists, else return None. The
    parameters stored in the npz (param_<name>) are checked as a safeguard."""
    if not path.exists():
        return None
    data = dict(np.load(path))
    for key, value in params.items():
        saved = data.get(f'param_{key}')
        if saved is None or not np.array_equal(saved, np.asarray(value)):
            raise ValueError(f'{path.name}: parameter {key} differs from the saved one')
    print(f'loaded {path.name}')
    return data


def save_simulation(path, params, **arrays):
    """Save the results and every parameter (as param_<name>) in an npz."""
    np.savez(path, **arrays, **{f'param_{k}': np.asarray(v) for k, v in params.items()})
    print(f'saved {path.name}')


# %% Theoretical distributions
m, n = RESONANCE
EPS_X_FINAL = m / n * EPSILON_Y    # perfect sharing, Eq. 46
EPS_Y_FINAL = n / m * EPSILON_X

# %% Tracking, with snapshots (loaded from SIM_FILE if already done)
SNAP_KEYS = ['snap_turns', 'snap_delta', 'jx_mean', 'jy_mean', 'p_x_init', 'p_y_init',
             'p_x_final', 'p_y_final', 'p_x_emp', 'p_y_emp', 'corr', 'n_alive']
CROSS_TURN = N_TURNS // 2    # delta = 0 (up to half a step) after this many turns
CROSS_KEYS = ['jx_cross', 'jy_cross']
sim = load_simulation(SIM_FILE, PARAMS)
if sim is not None and not all(k in sim for k in SNAP_KEYS + CROSS_KEYS):
    print(f'{SIM_FILE.name} was made by an older version of the script, simulating again')
    sim = None
if sim is None:
    rng = np.random.default_rng(SEED)
    x, px, y, py = initial_distribution(N_PART, EPSILON_X, EPSILON_Y, rng)
    deltas = np.linspace(DELTA_MAX, -DELTA_MAX, N_TURNS)
    omegas_y = omega_y_from_resonance(OMEGA_X, RESONANCE, deltas)
    snap_turns = np.unique(np.linspace(0, N_TURNS, N_SNAPSHOTS).round().astype(int))

    res = {k: np.empty(len(snap_turns)) for k in SNAP_KEYS if k != 'snap_turns'}
    i_snap = 0
    for turn in range(N_TURNS + 1):
        if turn == CROSS_TURN:    # all the actions at the crossing
            cross = dict(zip(CROSS_KEYS, actions(x, px, y, py)))
        if turn == snap_turns[i_snap]:    # state after `turn` turns
            jx, jy = actions(x, px, y, py)
            alive = np.isfinite(jx) & np.isfinite(jy)
            jx, jy = jx[alive], jy[alive]
            res['snap_delta'][i_snap] = deltas[min(turn, N_TURNS - 1)]    # last turn done
            res['jx_mean'][i_snap], res['jy_mean'][i_snap] = jx.mean(), jy.mean()
            res['n_alive'][i_snap] = alive.sum()
            res['corr'][i_snap] = np.corrcoef(jx, jy)[0, 1]
            for plane, j, eps_i, eps_f in [('x', jx, EPSILON_X, EPS_X_FINAL),
                                           ('y', jy, EPSILON_Y, EPS_Y_FINAL)]:
                for ref, eps in [('init', eps_i), ('final', eps_f), ('emp', j.mean())]:
                    res[f'p_{plane}_{ref}'][i_snap] = kstest(j, 'expon', args=(0, eps)).pvalue
            i_snap += 1
            if i_snap == len(snap_turns):
                break
        x, px, y, py = henon_step(x, px, y, py, OMEGA_X, omegas_y[turn])
        if turn % (N_TURNS // 10) == 0:
            print(f'turn {turn} / {N_TURNS}')
    save_simulation(SIM_FILE, PARAMS, snap_turns=snap_turns, **res, **cross)
    sim = dict(res, snap_turns=snap_turns, **cross)

snap_turns, snap_delta = sim['snap_turns'], sim['snap_delta']
jx_mean, jy_mean = sim['jx_mean'], sim['jy_mean']
pvals = {k: sim[k] for k in SNAP_KEYS if k.startswith('p_')}

print(f'{int(sim["n_alive"][-1])} / {N_PART} particles survived')
print(f'final: <Jx> = {jx_mean[-1]:.3e} (target {EPS_X_FINAL:.3e}), '
      f'<Jy> = {jy_mean[-1]:.3e} (target {EPS_Y_FINAL:.3e}), '
      f'KS p-values vs final: Jx {pvals["p_x_final"][-1]:.2e}, Jy {pvals["p_y_final"][-1]:.2e}')

turn_cross = snap_turns[np.argmax(snap_delta <= 0)]    # first snapshot with delta <= 0
SUPTITLE = (f'Crossing of the {RESONANCE} resonance in {N_TURNS:.0e} turns, '
            rf'$\omega_x$={OMEGA_X}, $\delta_{{max}}$={DELTA_MAX}, $K_r$={K_R}')


def mark_crossing(ax):
    ax.axvline(turn_cross, color='k', lw=0.8, label=r'resonance crossing ($\delta = 0$)')


# %% Plot 1: mean actions
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(snap_turns, jx_mean, color='C0', label=r'$\langle J_x \rangle$')
ax.plot(snap_turns, jy_mean, color='C3', label=r'$\langle J_y \rangle$')
ax.axhline(EPSILON_X, color='C0', ls=':', lw=1, label=r'initial $\varepsilon_x$')
ax.axhline(EPSILON_Y, color='C3', ls=':', lw=1, label=r'initial $\varepsilon_y$')
ax.axhline(EPS_X_FINAL, color='C0', ls='--', lw=1,
           label=r'perfect sharing $(m/n)\varepsilon_y$')
ax.axhline(EPS_Y_FINAL, color='C3', ls='--', lw=1,
           label=r'perfect sharing $(n/m)\varepsilon_x$')
mark_crossing(ax)
ax.set_xlabel('turn')
ax.set_ylabel('mean action')
ax.set_title('Mean actions')
ax.legend(fontsize=7)
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_emittance_evolution_{FIG_TAG}.png', dpi=200)
plt.show()


# %% Plot 2: KS p-values vs the expected distributions and vs the empirical-mean exponential
def plot_pvalues(ax, curves):
    """curves: list of (p-values, colour, line style, label)."""
    for p, color, ls, label in curves:
        below = p < P_FLOOR    # drawn as triangles on the bottom of the axis
        ax.plot(snap_turns, np.where(below, np.nan, p), ls=ls, marker='o', ms=2,
                color=color, label=label)
        ax.plot(snap_turns[below], np.full(below.sum(), P_FLOOR), 'v', ms=5, color=color,
                clip_on=False)
    ax.plot([], [], 'v', color='0.4', label=f'p < {P_FLOOR:g}')
    ax.axhline(P_THRESHOLD, color='0.5', ls=':', lw=0.8, label=f'p = {P_THRESHOLD}')
    mark_crossing(ax)
    ax.set_yscale('log')
    ax.set_ylim(P_FLOOR, 1.5)
    ax.set_ylabel('KS p-value')
    # outside the axes: the curves can fill the whole panel at large K_r
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))


fig, (ax_e, ax_m) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
# each reference only where it applies: initial before the crossing, final after
before = snap_delta > 0
plot_pvalues(ax_e, [(np.where(before, pvals['p_x_init'], pvals['p_x_final']), 'C0', '-', r'$J_x$'),
                    (np.where(before, pvals['p_y_init'], pvals['p_y_final']), 'C3', '-', r'$J_y$')])
ax_e.set_title(r'KS test vs the expected initial ($\delta > 0$) and final ($\delta < 0$) '
               'exponentials')
plot_pvalues(ax_m, [(pvals['p_x_emp'], 'C0', '-', r'$J_x$'),
                    (pvals['p_y_emp'], 'C3', '-', r'$J_y$')])
ax_m.set_title(r'KS test vs the exponential of mean $\langle J \rangle$ (biased)')
ax_m.set_xlabel('turn')
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_emittance_evolution_ks_{FIG_TAG}.png', dpi=200)
plt.show()

# %% Plot 3: mean Jy per group of Jx at the crossing, and Jx-Jy correlation vs turn
N_GROUPS = 10                  # groups of equal population, by increasing Jx
ok = np.isfinite(sim['jx_cross']) & np.isfinite(sim['jy_cross'])
jx_c, jy_c = sim['jx_cross'][ok], sim['jy_cross'][ok]
groups = np.array_split(np.argsort(jx_c), N_GROUPS)
jx_g = np.array([jx_c[g].mean() for g in groups])
jy_g = np.array([jy_c[g].mean() for g in groups])
jy_err = np.array([jy_c[g].std(ddof=1) / np.sqrt(len(g)) for g in groups])    # error on the mean

fig, (ax_s, ax_c) = plt.subplots(2, 1, figsize=(9, 9))
ax_s.errorbar(jx_g, jy_g, yerr=jy_err, fmt='o', ms=4, capsize=3, color='k',
              label=rf'mean $J_y$ of each group ({N_GROUPS} groups of equal population)')
ax_s.axhline(jy_c.mean(), color='0.5', ls='--', lw=1,
             label=r'$\langle J_y \rangle$ of all the particles (no correlation)')
ax_s.set_xlabel('mean $J_x$ of the group')
ax_s.set_ylabel('mean $J_y$ of the group')
ax_s.set_ylim(bottom=0)
ax_s.set_title(rf'Mean $J_y$ vs $J_x$ at the resonance crossing ($\delta = 0$, turn {CROSS_TURN})')
ax_s.legend(fontsize=7)

ax_c.plot(snap_turns, sim['corr'], 'o-', ms=2, color='k')
ax_c.axhline(0, color='0.5', lw=0.8)
mark_crossing(ax_c)
ax_c.set_xlabel('turn')
ax_c.set_ylabel(r'corr($J_x$, $J_y$)')
ax_c.set_title('Correlation between $J_x$ and $J_y$')
ax_c.legend(fontsize=7)
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_emittance_evolution_crossing_{FIG_TAG}.png', dpi=200)
plt.show()

# %% Plot 4: KS p-values (initial / final reference) with the Jx-Jy correlation (top),
# and with the p-values against the exponential of mean <J> (bottom), vs turn
fig, (ax, ax_b) = plt.subplots(2, 1, figsize=(11.5, 10), sharex=True)
plot_pvalues(ax, [(np.where(before, pvals['p_x_init'], pvals['p_x_final']), 'C0', '-',
                   r'KS p-value, $J_x$'),
                  (np.where(before, pvals['p_y_init'], pvals['p_y_final']), 'C3', '-',
                   r'KS p-value, $J_y$')])
ax_r = ax.twinx()    # correlation on the right axis
ax_r.plot(snap_turns, sim['corr'], 'o-', ms=2, color='C2', label='correlation (right axis)')
ax_r.set_ylabel(r'corr($J_x$, $J_y$)', color='C2')
ax_r.tick_params(axis='y', colors='C2')
handles = ax.get_legend_handles_labels()[0] + ax_r.get_legend_handles_labels()[0]
ax.get_legend().remove()
ax_r.legend(handles=handles, fontsize=7, loc='upper left', bbox_to_anchor=(1.09, 1))
ax.set_title(r'KS test vs the expected initial ($\delta > 0$) and final ($\delta < 0$) '
             'exponentials, and correlation', fontsize=10)
plot_pvalues(ax_b, [(np.where(before, pvals['p_x_init'], pvals['p_x_final']), 'C0', '-',
                     '$J_x$, vs initial / final'),
                    (np.where(before, pvals['p_y_init'], pvals['p_y_final']), 'C3', '-',
                     '$J_y$, vs initial / final'),
                    (pvals['p_x_emp'], 'C9', '--', r'$J_x$, vs mean $\langle J \rangle$ (biased)'),
                    (pvals['p_y_emp'], 'C1', '--', r'$J_y$, vs mean $\langle J \rangle$ (biased)')])
ax_b.set_title(r'KS test vs the expected initial / final exponentials and vs the exponential '
               r'of mean $\langle J \rangle$ (biased)', fontsize=10)
ax_b.set_xlabel('turn')
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_emittance_evolution_ks_corr_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
