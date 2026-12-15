# %%
"""Emittance sharing vs the adiabaticity parameter epsilon / K_r^2.

Same tracking as 02a (4D Henon-like map, exponential initial distribution,
omega_y swept linearly from m omega_x / n + delta_max to
m omega_x / n - delta_max in N turns), repeated for several values of the
number of turns N and of the multipole strength K_r. delta_max is kept fixed,
so that the geometry of the sweep (which part of the beam the coupling arc
crosses, kappa_geom, Eq. 51 of the paper) is the same in every case. The same
initial particles are used in every case.

Adiabaticity parameter (Bazzani, Capoani, Giovannozzi, EPJ Plus 137:594
(2022), Eqs. 52-54): with H = eps t J1 + H0(J1) + G H1(phi1, J1) and the time
rescaling t' = G t, the sweep only enters through eps / G^2, where

    eps = 2 delta_max / N    (sweep rate of delta, per turn).

G is proportional to K_r, so the ratio is computed as eps / K_r^2. The
exchange is adiabatic when this ratio is small. These scans are done:

  1. N varied at fixed K_r,
  2. K_r varied at fixed N,
  3. N and K_r varied together at constant eps / K_r^2, for two values of
     this ratio (the smaller one uses larger K_r for the same N).

If eps / K_r^2 is the only relevant parameter, scans 1 and 2 give the same
curve, and scan 3 gives the same result for every (N, K_r). Note that K_r
also scales the amplitude detuning (alpha ~ K_r^2) and, at fixed emittance,
the size of the beam compared with the nonlinearity, which can break this
scaling.

Figure of merit (Eq. 56 of the paper):

    P_na = 1 - (<Jx,f> - <Jx,i>) / ((m/n) <Jy,i> - <Jx,i>),

0 for a perfect sharing, 1 for no sharing. The theoretical final values for a
perfect sharing are <Jx,f> = (m/n) <Jy,i> and <Jy,f> = (n/m) <Jx,i> (Eq. 46).

Goodness of fit: for a perfect sharing the final distribution is
rho_f = exp(-Jx/eps_x,f - Jy/eps_y,f) / (eps_x,f eps_y,f) (Eq. 45), with the
target emittances above. It factorises, so each final marginal is tested
against its exponential with a one-sample Kolmogorov-Smirnov test (the
emittances are fixed by the theory, not fitted on the sample). A small
p-value rejects the perfect-sharing distribution; a large one only means that
no deviation is detected with N_PART particles.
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
FIG_PREFIX = '02b'
OMEGA_X = 2.602                # horizontal phase advance per turn [rad]
RESONANCE = (1, 2)             # (m, n) of m omega_x - n omega_y = 2 pi k
RESONANCE_K = 0                # integer k of the resonance condition
DELTA_MAX = 0.1                # largest distance to the resonance [rad], fixed

ORDER_R = 2                    # multipole order r of the kick
J_R = 0.0                      # skew multipole strength J_r
BETA_X = 1.0
BETA_Y = 1.0

# scan 1: N varied at fixed K_r
SCAN_N_K = 1.0
SCAN_N_VALUES = [int(1e3), int(3e3), int(1e4), int(3e4), int(1e5), int(3e5), int(1e6)]
# scan 2: K_r varied at fixed N (eps / K_r^2 from 2e-2 to 2e-8, wider than scan 1)
SCAN_K_N = int(1e5)
SCAN_K_VALUES = np.logspace(-2, 1, 13).round(4).tolist()    # 0.01 to 10, 4 points per decade
# scan 3: N and K_r varied together, K_r = sqrt(2 delta_max / (N ratio))
SCAN_CONST_RATIO = 2e-6
SCAN_CONST_RATIO_LOW = 1e-7    # second level, same N: K_r from 1.4 to 14
SCAN_CONST_N_VALUES = [int(1e4), int(3e4), int(1e5), int(3e5), int(1e6)]
# grid: every (N, K_r) pair, for the P_na colour map. Fewer particles per case
# (the first GRID_N_PART of the beam), since only the mean actions are needed
GRID_N_VALUES = np.logspace(3, 5, 33).round().astype(int).tolist()    # 1e3 to 1e5
GRID_K_VALUES = np.logspace(-2, 1, 49).round(4).tolist()             # 0.01 to 10
GRID_N_PART = int(1e4)

N_PART = int(1e4)              # particles per case
EPSILON_X = 1e-4               # initial emittances (mean actions)
EPSILON_Y = 1e-4
SEED = 1234
P_FLOOR = 1e-4                 # bottom of the p-value axis; smaller p drawn as triangles

FIG_TAG = (f'wx{OMEGA_X}_res{RESONANCE[0]}-{RESONANCE[1]}_dmax{DELTA_MAX}'
           f'_r{ORDER_R}_J{J_R}_part{N_PART:.0e}_ex{EPSILON_X:.0e}_ey{EPSILON_Y:.0e}')

# Simulation saved next to the figures; only simulated if this file is missing
PARAMS = dict(OMEGA_X=OMEGA_X, RESONANCE=RESONANCE, RESONANCE_K=RESONANCE_K,
              DELTA_MAX=DELTA_MAX, ORDER_R=ORDER_R, J_R=J_R, BETA_X=BETA_X, BETA_Y=BETA_Y,
              SCAN_N_K=SCAN_N_K, SCAN_N_VALUES=SCAN_N_VALUES, SCAN_K_N=SCAN_K_N,
              SCAN_K_VALUES=SCAN_K_VALUES, SCAN_CONST_RATIO=SCAN_CONST_RATIO,
              SCAN_CONST_RATIO_LOW=SCAN_CONST_RATIO_LOW,
              SCAN_CONST_N_VALUES=SCAN_CONST_N_VALUES, GRID_N_VALUES=GRID_N_VALUES,
              GRID_K_VALUES=GRID_K_VALUES, GRID_N_PART=GRID_N_PART, N_PART=N_PART,
              EPSILON_X=EPSILON_X, EPSILON_Y=EPSILON_Y, SEED=SEED)
# the hash covers every parameter, so a different set of parameters never
# gives the same file name (FIG_TAG alone does not contain all of them)
PARAMS_HASH = hashlib.sha1(repr(sorted(PARAMS.items())).encode()).hexdigest()[:8]
SIM_FILE = FIG_DIR / f'{FIG_PREFIX}_simulation_{FIG_TAG}_{PARAMS_HASH}.npz'
SCAN_KEYS = {'N varied': 'scanN', 'K_r varied': 'scanK', 'constant ratio': 'scanC',
             'constant low ratio': 'scanD'}


# %% Functions (same as 02a)
def omega_y_from_resonance(omega_x, resonance, delta, k=RESONANCE_K):
    """omega_y at a distance delta from m omega_x - n omega_y = 2 pi k."""
    m, n = resonance
    return (m * omega_x - 2 * np.pi * k) / n + delta


def henon_step(x, px, y, py, omega_x, omega_y, k_r,
               order=ORDER_R, j_r=J_R, beta_x=BETA_X, beta_y=BETA_Y):
    """One turn of the map for every particle at once (numpy arrays).

    The multipole kick is applied first, then the rotation in each plane.
    omega_x, omega_y and k_r may be scalars or arrays broadcastable to x.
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


def run_sharing(coords, n_turns, k_values, name):
    """Sweep the resonance for each case (n_turns[c] turns, strength k_values[c]).

    All the cases are tracked together, each with a copy of the initial
    particles. They are sorted by decreasing N, so the cases still sweeping
    at a given turn are the first ones and the finished ones are dropped.
    Returns, in the input order, the lists of the final Jx and Jy arrays of
    each case (lost particles removed).
    """
    n_turns, k_values = np.asarray(n_turns), np.asarray(k_values, dtype=float)
    order = np.argsort(n_turns)[::-1]
    n_sorted, k_sorted = n_turns[order], k_values[order]
    n_cases, n_part = len(n_sorted), len(coords[0])
    x, px, y, py = (np.tile(c, n_cases) for c in coords)
    n_of_particle = np.repeat(n_sorted, n_part)
    k_of_particle = np.repeat(k_sorted, n_part)
    omega_y_res = omega_y_from_resonance(OMEGA_X, RESONANCE, 0.0)

    jx_f, jy_f = [None] * n_cases, [None] * n_cases
    n_active = n_cases
    for turn in range(n_sorted[0]):
        sl = slice(0, n_active * n_part)
        delta = DELTA_MAX * (1 - 2 * turn / (n_of_particle[sl] - 1))    # +dmax -> -dmax
        x[sl], px[sl], y[sl], py[sl] = henon_step(x[sl], px[sl], y[sl], py[sl], OMEGA_X,
                                                  omega_y_res + delta, k_of_particle[sl])
        while n_active > 0 and turn == n_sorted[n_active - 1] - 1:    # end of a sweep
            c = n_active - 1
            part = slice(c * n_part, (c + 1) * n_part)
            jx, jy = actions(x[part], px[part], y[part], py[part])
            alive = np.isfinite(jx) & np.isfinite(jy)
            if not alive.all():
                print(f'{name}: N = {n_sorted[c]:.0e}, K_r = {k_sorted[c]:.3g}: '
                      f'{n_part - alive.sum()} particles lost')
            jx_f[c], jy_f[c] = jx[alive], jy[alive]
            print(f'{name}: N = {n_sorted[c]:.0e}, K_r = {k_sorted[c]:.3g} done')
            n_active -= 1

    unsort = np.argsort(order)
    return [jx_f[c] for c in unsort], [jy_f[c] for c in unsort]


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


# %% Initial distribution
rng = np.random.default_rng(SEED)
coords = initial_distribution(N_PART, EPSILON_X, EPSILON_Y, rng)
jx0, jy0 = actions(*coords)
jx_i, jy_i = jx0.mean(), jy0.mean()
m, n = RESONANCE

# %% Scans: each one is a dict with N, K_r, ratio, final <Jx>, <Jy> and P_na
scan_defs = {
    'N varied': (np.array(SCAN_N_VALUES), np.full(len(SCAN_N_VALUES), SCAN_N_K)),
    'K_r varied': (np.full(len(SCAN_K_VALUES), SCAN_K_N), np.array(SCAN_K_VALUES)),
    'constant ratio': (np.array(SCAN_CONST_N_VALUES),
                       np.sqrt(2 * DELTA_MAX / (np.array(SCAN_CONST_N_VALUES) * SCAN_CONST_RATIO))),
    'constant low ratio': (np.array(SCAN_CONST_N_VALUES),
                           np.sqrt(2 * DELTA_MAX / (np.array(SCAN_CONST_N_VALUES)
                                                    * SCAN_CONST_RATIO_LOW))),
}
scans = {}
eps_x_th, eps_y_th = m / n * jy_i, n / m * jx_i    # target emittances (Eq. 46)
sim = load_simulation(SIM_FILE, PARAMS)
final_actions = {}
for name, (n_turns, k_values) in scan_defs.items():
    key = SCAN_KEYS[name]
    if sim is None:
        jx_list, jy_list = run_sharing(coords, n_turns, k_values, name)
    else:    # final actions of each case, lost particles stored as nan
        jx_list = [j[np.isfinite(j)] for j in sim[f'{key}_jx']]
        jy_list = [j[np.isfinite(j)] for j in sim[f'{key}_jy']]
    final_actions[f'{key}_jx'] = np.array([np.pad(j, (0, N_PART - len(j)), constant_values=np.nan)
                                           for j in jx_list])
    final_actions[f'{key}_jy'] = np.array([np.pad(j, (0, N_PART - len(j)), constant_values=np.nan)
                                           for j in jy_list])
    jx_f = np.array([j.mean() for j in jx_list])
    jy_f = np.array([j.mean() for j in jy_list])
    ratio = 2 * DELTA_MAX / n_turns / k_values**2    # eps / K_r^2
    # KS test of each final marginal against the target exponential
    p_x = np.array([kstest(j, 'expon', args=(0, eps_x_th)).pvalue for j in jx_list])
    p_y = np.array([kstest(j, 'expon', args=(0, eps_y_th)).pvalue for j in jy_list])
    scans[name] = dict(N=n_turns, K=k_values, ratio=ratio, jx=jx_f, jy=jy_f,
                       pna=p_na(jx_i, jy_i, jx_f), p_x=p_x, p_y=p_y)
    for c in range(len(n_turns)):
        print(f'{name}: N = {n_turns[c]:.0e}, K_r = {k_values[c]:.3g}, '
              f'eps/K^2 = {ratio[c]:.2e}: <Jx,f> = {jx_f[c]:.3e}, '
              f'<Jy,f> = {jy_f[c]:.3e}, P_na = {scans[name]["pna"][c]:.3f}, '
              f'KS p-values: Jx {p_x[c]:.2e}, Jy {p_y[c]:.2e}')

# %% Grid in (N, K_r) for the P_na colour map
grid_N, grid_K = np.meshgrid(GRID_N_VALUES, GRID_K_VALUES)    # shape (n_K, n_N)
grid_coords = tuple(c[:GRID_N_PART] for c in coords)
gjx_i, gjy_i = (j[:GRID_N_PART].mean() for j in (jx0, jy0))
if sim is None:
    grid_jx, grid_jy = np.empty(grid_N.shape), np.empty(grid_N.shape)
    for i in range(len(GRID_K_VALUES)):    # one K_r at a time, to limit the memory used
        jx_list, jy_list = run_sharing(grid_coords, grid_N[i], grid_K[i], 'grid')
        grid_jx[i] = [j.mean() for j in jx_list]
        grid_jy[i] = [j.mean() for j in jy_list]
    final_actions.update(grid_jx_mean=grid_jx, grid_jy_mean=grid_jy)
    save_simulation(SIM_FILE, PARAMS, **final_actions)
else:
    grid_jx, grid_jy = sim['grid_jx_mean'], sim['grid_jy_mean']
grid_pna = p_na(gjx_i, gjy_i, grid_jx)


# %% Plot helpers
def plot_reference_actions(ax):
    ax.axhline(m / n * jy_i, color='C0', ls='--', lw=1,
               label=r'perfect sharing $(m/n)\langle J_{y,i} \rangle$')
    ax.axhline(n / m * jx_i, color='C3', ls='--', lw=1,
               label=r'perfect sharing $(n/m)\langle J_{x,i} \rangle$')
    ax.axhline(jx_i, color='C0', ls=':', lw=1, label=r'initial $\langle J_x \rangle$')
    ax.axhline(jy_i, color='C3', ls=':', lw=1, label=r'initial $\langle J_y \rangle$')


RATIO_LABEL = r'$\epsilon / K_r^2 = 2\delta_{max} / (N K_r^2)$'
SUPTITLE = (f'Crossing of the {RESONANCE} resonance, '
            rf'$\omega_x$={OMEGA_X}, $\delta_{{max}}$={DELTA_MAX}')

# %% Plot 1: N varied and K_r varied, vs eps / K_r^2
styles = {'N varied': ('o', '-', f'N varied, $K_r$={SCAN_N_K}'),
          'K_r varied': ('^', '--', f'$K_r$ varied, N={SCAN_K_N:.0e}')}
fig, (ax_j, ax_p) = plt.subplots(1, 2, figsize=(12, 4.8))
for name, (marker, ls, label) in styles.items():
    s = scans[name]
    ax_j.plot(s['ratio'], s['jx'], marker=marker, ls=ls, color='C0',
              label=r'$\langle J_x \rangle$ final, ' + label)
    ax_j.plot(s['ratio'], s['jy'], marker=marker, ls=ls, color='C3',
              label=r'$\langle J_y \rangle$ final, ' + label)
    ax_p.plot(s['ratio'], s['pna'], marker=marker, ls=ls, color='k', label=label)
plot_reference_actions(ax_j)
for ax in (ax_j, ax_p):
    ax.set_xscale('log')
    ax.set_xlabel(RATIO_LABEL)
ax_j.set_ylabel('mean action')
ax_j.set_title('Final mean actions')
ax_j.legend(fontsize=6)
ax_p.axhline(0, color='0.6', lw=0.8)
ax_p.set_ylabel(r'$P_{na}$')
ax_p.set_ylim(0, 1)
ax_p.set_title(r'Figure of merit $P_{na}$ (0: perfect sharing, 1: none)')
ax_p.legend(fontsize=8)
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_sharing_adiabaticity_{FIG_TAG}.png', dpi=200)
plt.show()

# %% Plot 2: N and K_r varied together at constant eps / K_r^2
s = scans['constant ratio']
fig, (ax_j, ax_p) = plt.subplots(1, 2, figsize=(12, 4.8))
ax_j.plot(s['N'], s['jx'], 'o-', color='C0', label=r'$\langle J_x \rangle$ final')
ax_j.plot(s['N'], s['jy'], 's-', color='C3', label=r'$\langle J_y \rangle$ final')
plot_reference_actions(ax_j)
ax_p.plot(s['N'], s['pna'], 'o-', color='k')
ax_p.axhline(0, color='0.6', lw=0.8)
for c in range(len(s['N'])):    # K_r of each point
    ax_p.annotate(f'$K_r$={s["K"][c]:.2f}', (s['N'][c], s['pna'][c]),
                  textcoords='offset points', xytext=(4, 4), fontsize=7)
for ax in (ax_j, ax_p):
    ax.set_xscale('log')
    ax.set_xlabel(r'N (with $K_r = \sqrt{2\delta_{max} / (N\, \epsilon/K_r^2)}$)')
ax_j.set_ylabel('mean action')
ax_j.set_title('Final mean actions')
ax_j.legend(fontsize=7)
ax_p.set_ylabel(r'$P_{na}$')
ax_p.set_ylim(0, 1)
ax_p.set_title(r'Figure of merit $P_{na}$')
fig.suptitle(SUPTITLE + rf', constant $\epsilon / K_r^2$ = {SCAN_CONST_RATIO:.0e}')
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_sharing_adiabaticity_const_ratio{SCAN_CONST_RATIO:.0e}_{FIG_TAG}.png',
            dpi=200)
plt.show()

# %% Plot 3: KS p-values of all the scans vs eps / K_r^2 (top), and of the
# constant low ratio scan alone vs K_r (bottom)
# colour: plane (Jx / Jy); marker and line: scan (same styles as plot 1)
scan_styles = {'N varied': ('o', '-', f'N varied, $K_r$={SCAN_N_K}'),
               'K_r varied': ('^', '--', f'$K_r$ varied, N={SCAN_K_N:.0e}'),
               'constant ratio': ('D', 'none', 'N and $K_r$ varied, '
                                  rf'$\epsilon / K_r^2$ = {SCAN_CONST_RATIO:.0e}'),
               'constant low ratio': ('s', 'none', 'N and $K_r$ varied, '
                                      rf'$\epsilon / K_r^2$ = {SCAN_CONST_RATIO_LOW:.0e}')}
fig, (ax, ax_k) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[3, 2])
for name, (marker, ls, _) in scan_styles.items():
    s = scans[name]
    for p, color in [(s['p_x'], 'C0'), (s['p_y'], 'C3')]:
        below = p < P_FLOOR    # drawn as triangles on the bottom of the axis
        ax.plot(s['ratio'], np.where(below, np.nan, p), marker=marker, ls=ls, color=color,
                mfc='none' if name.startswith('constant') else color)
        if below.any():    # an empty unclipped line breaks tight_layout
            ax.plot(s['ratio'][below], np.full(below.sum(), P_FLOOR), 'v', ms=6, color=color,
                    clip_on=False)
# legend: planes by colour, scans by marker
handles = [ax.plot([], [], color='C0', lw=2, label=r'$J_x$ vs target exponential')[0],
           ax.plot([], [], color='C3', lw=2, label=r'$J_y$ vs target exponential')[0]]
handles += [ax.plot([], [], marker=marker, ls=ls, color='0.3', label=label,
                    mfc='none' if ls == 'none' else '0.3')[0]
            for marker, ls, label in scan_styles.values()]
handles += [ax.plot([], [], 'v', color='0.4', label=f'p < {P_FLOOR:g}')[0],
            ax.axhline(0.05, color='0.5', ls=':', lw=0.8, label='p = 0.05')]
ax.legend(handles=handles, fontsize=7)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(P_FLOOR, 1)
ax.set_xlabel(RATIO_LABEL)
ax.set_ylabel('KS p-value')
ax.set_title('KS test of the final actions against the perfect-sharing distribution')
s, marker = scans['constant low ratio'], scan_styles['constant low ratio'][0]
for p, color, plane in [(s['p_x'], 'C0', '$J_x$'), (s['p_y'], 'C3', '$J_y$')]:
    below = p < P_FLOOR
    ax_k.plot(s['K'], np.where(below, np.nan, p), marker=marker, ls='none', color=color,
              mfc='none', label=plane)
    if below.any():
        ax_k.plot(s['K'][below], np.full(below.sum(), P_FLOOR), 'v', ms=6, color=color,
                  clip_on=False)
ax_k.plot([], [], 'v', color='0.4', label=f'p < {P_FLOOR:g}')
ax_k.axhline(0.05, color='0.5', ls=':', lw=0.8, label='p = 0.05')
ax_k.set_xscale('log')
ax_k.set_yscale('log')
ax_k.set_ylim(P_FLOOR, 1.5)
ax_k.set_xlabel(r'$K_r$ (with $N = 2\delta_{max} / (K_r^2\, \epsilon/K_r^2)$)')
ax_k.set_ylabel('KS p-value')
ax_k.set_title(rf'Constant $\epsilon / K_r^2$ = {SCAN_CONST_RATIO_LOW:.0e} only')
ax_k.legend(fontsize=7)
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_sharing_adiabaticity_ks_{FIG_TAG}.png', dpi=200)
plt.show()

# %% Plot 4: colour map of P_na in the (N, K_r) plane, with its level sets and the
# lines of constant eps / K_r^2
PNA_LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 0.99]


def log_edges(v):
    """Cell edges for pcolormesh on a log axis: geometric midpoints."""
    lv = np.log10(v)
    mid = (lv[:-1] + lv[1:]) / 2
    return 10 ** np.r_[2 * lv[0] - mid[0], mid, 2 * lv[-1] - mid[-1]]


fig, ax = plt.subplots(figsize=(8, 6))
mesh = ax.pcolormesh(log_edges(np.array(GRID_N_VALUES, dtype=float)),
                     log_edges(np.array(GRID_K_VALUES)), grid_pna,
                     cmap='viridis', vmin=0, vmax=1, shading='flat')
fig.colorbar(mesh, ax=ax, label=r'$P_{na}$ (0: perfect sharing, 1: none)')
# lines of constant eps / K_r^2: K_r = sqrt(2 delta_max / (N ratio))
nn = log_edges(np.array(GRID_N_VALUES, dtype=float))[[0, -1]]
for ratio in 10.0 ** np.arange(-9, 0):
    ax.plot(nn, np.sqrt(2 * DELTA_MAX / (nn * ratio)), color='w', lw=0.6, ls='--')
    kk = np.sqrt(2 * DELTA_MAX / (nn[-1] * ratio))
    if GRID_K_VALUES[0] <= kk <= GRID_K_VALUES[-1]:
        ax.annotate(f'{ratio:.0e}', (nn[-1], kk), color='w', fontsize=7,
                    ha='right', va='bottom')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(log_edges(np.array(GRID_N_VALUES, dtype=float))[[0, -1]])
ax.set_ylim(log_edges(np.array(GRID_K_VALUES))[[0, -1]])
# level sets of P_na (after the log scales, needed to place the labels)
cs = ax.contour(grid_N, grid_K, grid_pna, levels=PNA_LEVELS, colors='r', linewidths=1.2)
ax.clabel(cs, fmt='%g', fontsize=7, inline_spacing=2)
ax.plot([], [], 'r', lw=1.2, label='level sets of $P_{na}$')
ax.plot([], [], color='w', lw=0.6, ls='--', label=r'constant $\epsilon / K_r^2$')
ax.legend(fontsize=7, loc='lower left', facecolor='0.4', labelcolor='w')
ax.set_xlabel('N (turns of the sweep)')
ax.set_ylabel('$K_r$')
ax.set_title(r'$P_{na}$ vs N and $K_r$, '
             f'{GRID_N_PART:.0e} particles per case', fontsize=9)
fig.suptitle(SUPTITLE)
fig.tight_layout()
fig.savefig(FIG_DIR / f'{FIG_PREFIX}_sharing_adiabaticity_pna_map_{FIG_TAG}.png', dpi=200)
plt.show()

# %%
