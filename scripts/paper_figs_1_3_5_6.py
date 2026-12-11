"""Companion paper, figures 1, 3, 5 and 6 (6 = former figures 6 and 7 merged). Run from the repository root.
Fig. 1: schematic of the modes of one skyrmion and of the skyrmion lattice, with their irreducible representations and the couplings.
Fig. 3: P*/d^2 versus b = h/d^2: continuum radial eigenproblem (d -> 0), Belavin-Polyakov profile, self-consistent continuum and lattice Hessian.
Fig. 5: single skyrmion on the mirror line (d = 0.4, h = 0.25): A-C separation versus P, and the Landau landscape with the cubic term.
Fig. 6: skyrmion lattice: (a) rot120 shifts and K-point displacements (6 x 6 box, P = -0.04), (b) aligned + bisector strain,
        (c) E* = E(aligned + optimal E2 strain) - E(rigid lattice) versus P for simple shear and bisector strain, (d) optimal strain.
Inputs: data/radial_mode*.csv, mirror_onset_hessian.csv, dmi_scan_mirror.csv, mirror_onset_finescan.csv, landau_coupling_summary.csv,
        skx_box6_centres.csv, skx_shear_fine_summary.csv, skx_strain_orientation_summary*.csv"""
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch

BLUE, ORANGE, AQUA, GREY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
MK = dict(ms=6, mec='white', mew=1.5)

# ---------------- Fig. 1 ----------------
fig, axs = plt.subplots(1, 5, figsize=(12.5, 3.3), constrained_layout=True)
def sk(ax, cA=(0, 0), cC=(0, 0), wA=(1, 1), wC=(1, 1), ang=0):
    ax.add_patch(Ellipse(cA, 2 * wA[0], 2 * wA[1], angle=ang, fc=BLUE, alpha=0.25, ec=BLUE, lw=2))
    ax.add_patch(Ellipse(cC, 2 * wC[0], 2 * wC[1], angle=ang, fc=ORANGE, alpha=0.25, ec=ORANGE, lw=2, ls='--'))
    ax.plot(*cA, 'o', color=BLUE, ms=4); ax.plot(*cC, 'o', color=ORANGE, ms=4)
titles = ['symmetric skyrmion', 'A–C relative shift\n$m = 1$, $E_2$ ($\\psi$)', 'elliptic distortion\n$m = 2$, $E_2$ ($q$)',
          'radius difference\n$m = 0$, $B$ on the mirror line\n($A_1$ of $C_{3v}$, source $\\delta$)', 'skyrmion-lattice shear\n$E_2$ ($\\varepsilon$)']
sk(axs[0]); sk(axs[1], (0.25, 0), (-0.25, 0)); sk(axs[2], wA=(1.2, 0.8), wC=(1.2, 0.8), ang=30); sk(axs[3], wA=(1.15, 1.15), wC=(0.85, 0.85))
pts = np.array([(i + 0.5 * j, j * np.sqrt(3) / 2) for i in range(-2, 3) for j in range(-2, 3)]) * 0.9
eps = 0.25; F = np.array([[1 - eps / 2, 0], [0, 1 + eps / 2]])
for p in pts:
    axs[4].add_patch(Circle(p, 0.08, fc=GREY, ec='none', alpha=0.5)); q = F @ p; axs[4].add_patch(Circle(q, 0.13, fc=INK, ec='none'))
for ax, t in zip(axs, titles):
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(t, fontsize=9.5, color=INK)
axs[0].text(0, -1.55, 'A (solid), C (dashed)\nB: hub, opposite', ha='center', fontsize=8, color=INK2)
fig.text(0.5, 0.02, 'couplings allowed by $C_{6v}$:   $-c_3\\,\\mathrm{Re}\\,\\psi^3$ (with $\\psi\\psi q$),   $\\lambda\\,\\mathrm{Re}(\\psi^*\\varepsilon)$,   '
         '$g\\,\\delta\\,\\phi_{A_1}$ and $w\\,\\phi_{A_1}^2|\\psi|^2$', ha='center', fontsize=10, color=INK)
fig.savefig('figures/paper_fig1_modes_schematic.png', dpi=200)

# ---------------- Fig. 3 ----------------
r = pd.read_csv('data/radial_mode.csv', skiprows=1); bp = pd.read_csv('data/radial_mode_bp.csv', skiprows=1)
hs = pd.read_csv('data/mirror_onset_hessian.csv', skiprows=1).drop_duplicates(['d', 'h'])
fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
u = r[r.kind == 'universal']; ax.plot(u.b, u.P_star_over_d2, '-', color=BLUE, lw=2, label='continuum, $d \\to 0$')
ax.plot(bp.b, bp.P_BP, '--', color=AQUA, lw=2, label='Belavin–Polyakov profile')
sc = r[r.kind == 'self-consistent']; ax.plot(sc.b, sc.P_star_over_d2, 's', color=BLUE, mfc='white', mew=1.5, ms=6, label='continuum, finite $d$')
mk = {0.3: '^', 0.4: 'o', 0.5: 'D'}
for _, q in hs.iterrows():
    P = 1 - 2 * q.J_star; b = q.h / q.d ** 2
    if q.d == 0.3: ax.annotate('', (b, 0.025 / 0.09), (b, 0.025 / 0.09 + 0.02), arrowprops=dict(arrowstyle='->', color=ORANGE)); ax.plot(b, 0.025 / 0.09, '_', color=ORANGE, ms=10, mew=2); continue
    ax.plot(b, P / q.d ** 2, mk[q.d], color=ORANGE, **MK)
for d_, m_ in mk.items(): ax.plot([], [], m_, color=ORANGE, **MK, label=f'lattice Hessian, $d = {d_}$' + (' (upper bound)' if d_ == 0.3 else ''))
ax.set_xscale('log'); ax.set_xticks([1.3, 2, 3, 5, 8, 16]); ax.set_xticklabels(['1.3', '2', '3', '5', '8', '16']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('$b = h/d^2$'); ax.set_ylabel('$P^*/d^2$'); ax.set_ylim(0.1, 0.5); ax.legend(fontsize=8)
fig.savefig('figures/paper_fig3_threshold_scaling.png', dpi=200)

# ---------------- Fig. 5 ----------------
ms = pd.read_csv('data/dmi_scan_mirror.csv', comment='#'); ms = ms[ms.J_CA <= 0.535]
fs = pd.read_csv('data/mirror_onset_finescan.csv', skiprows=1)
lc = pd.read_csv('data/landau_coupling_summary.csv').iloc[0]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
ax.plot(1 - 2 * ms.J_CA, ms.sep_AC, 'o', color=INK, **MK, label='lattice relaxation (scan)')
for dirn, c, m in (('up', BLUE, 's'), ('down', ORANGE, 'D')):
    g = fs[fs.direction == dirn]; ax.plot(1 - 2 * g.J_CA, g.sep_AC, m, color=c, **MK, label=f'fine scan, $J_{{CA}}$ {"up" if dirn == "up" else "down"}')
Pst = 1 - 2 * 0.483677; Pf = np.linspace(-0.07, Pst, 200)
g = fs[(1 - 2 * fs.J_CA) < Pst - 0.002]; A = np.sum(g.sep_AC * np.sqrt(Pst - (1 - 2 * g.J_CA))) / np.sum(Pst - (1 - 2 * g.J_CA))
ax.plot(Pf, A * np.sqrt(Pst - Pf), color=GREY, lw=1.5, ls='--', label='$s \\propto \\sqrt{P^* - P}$')
ax.axvline(Pst, color=INK2, lw=0.8, ls=':'); ax.text(Pst + 0.004, 1.0, '$P^*$', color=INK2)
ax.set_xlabel('$P$'); ax.set_ylabel('A–C core separation $s$'); ax.invert_xaxis(); ax.legend(fontsize=8); ax.set_title('(a)', loc='left', fontsize=10)
ax = axs[1]
lam, c3, b = -0.004, lc.c3, 4 * lc.beff_over_4
x = np.linspace(-1.1, 1.1, 301); X, Y = np.meshgrid(x, x); Aa = np.hypot(X, Y); ph = np.arctan2(Y, X)
E = lam / 2 * Aa ** 2 - c3 * Aa ** 3 * np.cos(3 * ph) * 8 + b / 4 * Aa ** 4
cs = ax.contourf(X, Y, E, levels=24, cmap='Blues_r'); ax.contour(X, Y, E, levels=24, colors='white', linewidths=0.3)
ax.set_aspect('equal'); ax.set_xlabel('Re $\\psi$'); ax.set_ylabel('Im $\\psi$'); ax.set_title('(b) $\\frac{a}{2}|\\psi|^2 - c_3\\,\\mathrm{Re}\\,\\psi^3 + \\frac{b}{4}|\\psi|^4$, $a < 0$ (cubic term enlarged)', loc='left', fontsize=9)
for k in range(3):
    ang = 2 * np.pi * k / 3; ax.plot(0.75 * np.cos(ang), 0.75 * np.sin(ang), 'o', color=ORANGE, **MK)
fig.savefig('figures/paper_fig5_single_skyrmion_onset.png', dpi=200)

# ---------------- Fig. 6 ----------------
cz = pd.read_csv('data/skx_box6_centres.csv'); cz = cz[(cz.seed == 'rot120') & (np.isclose(cz.P, -0.04))]
s1 = pd.read_csv('data/skx_shear_fine_summary.csv'); o25 = pd.read_csv('data/skx_strain_orientation_summary.csv'); o35 = pd.read_csv('data/skx_strain_orientation_summary_h035.csv')
fig = plt.figure(figsize=(12, 7.2), constrained_layout=True); gs = fig.add_gridspec(2, 2)
ax = fig.add_subplot(gs[0, 0]); b1 = np.array([18, 0.]); b2 = np.array([9, 18 * np.sqrt(3) / 2])
for _, q in cz.iterrows():
    p0 = q.i * b1 + q.j * b2; u = 10 * np.array([q.ux, q.uy]); s = 6 * np.array([q.sx, q.sy])
    ax.plot(*p0, 'o', color=GREY, ms=5); ax.plot(*(p0 + u), 'o', color=INK, ms=6); ax.plot(*np.array([p0, p0 + u]).T, '-', color=GREY, lw=1)
    ax.annotate('', p0 + u + s, p0 + u, arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
ax.set_aspect('equal'); ax.axis('off'); ax.set_title('(a) rigid lattice: rot120 shifts (orange, ×6) and K-point displacements (grey → black, ×10)', loc='left', fontsize=9.5)
ax = fig.add_subplot(gs[0, 1]); eps = 0.12; F = np.array([[1 - eps / 2, 0], [0, 1 + eps / 2]])
for i in range(6):
    for j in range(6):
        p0 = i * b1 + j * b2; p = F @ p0; ax.plot(*p0, 'o', color=GREY, ms=3); ax.plot(*p, 'o', color=INK, ms=7)
        ax.annotate('', p + np.array([-5.5, 0]), p, arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
ax.set_aspect('equal'); ax.axis('off'); ax.set_title('(b) aligned shifts along a bond, lattice stretched along the bisector ($\\varepsilon$ = 0.12)', loc='left', fontsize=9.5)
ax = fig.add_subplot(gs[1, 0])
for h, c in ((0.25, BLUE), (0.35, ORANGE)):
    g = s1[s1.h == h]; ax.plot(g.P, g.E_star * 1e4, 'o--', color=c, lw=1.5, mfc='white', mew=1.5, ms=6, label=f'$h = {h}$, simple shear')
    o = o25 if h == 0.25 else o35; key = 'phase180_Estar' if h == 0.25 else 'E_star_bisector'
    o = o[o.P >= -0.06]; ax.plot(o.P, o[key] * 1e4, 'o-', color=c, lw=2, **MK, label=f'$h = {h}$, bisector strain')
ax.axhline(0, color=INK2, lw=0.6); ax.axhspan(-1, 1, color='#efefef', zorder=0); ax.text(0.019, 1.4, 'resolution', fontsize=8, color=INK2)
for Ps, c in ((0.03, BLUE), (0.04, ORANGE)): ax.axvline(Ps, color=c, lw=0.8, ls=':')
ax.set_xlim(0.045, -0.065); ax.set_ylim(-60, 8); ax.set_xlabel('$P$'); ax.set_ylabel('$E^*$  ($10^{-4}$ per skyrmion)'); ax.legend(fontsize=8, loc='lower left')
ax.set_title('(c) aligned + strained minus rigid lattice; dotted: onset of the shift $P_s$', loc='left', fontsize=9.5)
ax = fig.add_subplot(gs[1, 1])
for h, c in ((0.25, BLUE), (0.35, ORANGE)):
    g = s1[(s1.h == h) & (s1.E_star < 0)]; ax.plot(g.P, g.gamma_opt, 'o--', color=c, lw=1.5, mfc='white', mew=1.5, ms=6, label=f'$h = {h}$, simple shear $\\gamma^*$')
    o = o25 if h == 0.25 else o35; sig = o['phase180_sigma'] if h == 0.25 else o['sigma_bisector']
    Cc = s1[s1.h == h].set_index(s1[s1.h == h].P.round(3)).C.reindex(o.P.round(3)).values
    est = (o['phase180_Estar'] if h == 0.25 else o['E_star_bisector']) < 0
    ax.plot(o.P[est], (sig / Cc)[est], 'o-', color=c, lw=2, **MK, label=f'$h = {h}$, bisector $|\\varepsilon^*|$')
ax.set_xlim(0.045, -0.085); ax.set_xlabel('$P$'); ax.set_ylabel('optimal strain'); ax.legend(fontsize=8); ax.set_title('(d) size of the spontaneous strain', loc='left', fontsize=9.5)
fig.savefig('figures/paper_fig6_ferroelastic_lattice.png', dpi=200)
