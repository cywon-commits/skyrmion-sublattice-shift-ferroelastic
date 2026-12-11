"""Companion paper, figures 1, 3, 5 and 6 (6 = former figures 6 and 7 merged). Run from the repository root.
Fig. 1: schematic of the modes of one skyrmion and of the skyrmion lattice, with their irreducible representations and the couplings.
Fig. 3: P*/d^2 versus b = h/d^2: continuum radial eigenproblem (d -> 0), Belavin-Polyakov profile, self-consistent continuum and lattice Hessian.
Fig. 5: single skyrmion on the mirror line (d = 0.4, h = 0.25): (a)-(d) relaxed textures across the onset (n_z = 0 contours of A, B, C),
        (e) A-C separation versus P, (f) the Landau landscape with the cubic term.
Fig. 6: skyrmion lattice: (a) rot120 shifts and K-point displacements (6 x 6 box, P = -0.04), (b) aligned + bisector strain,
        (c) E* = E(aligned + optimal E2 strain) - E(rigid lattice) versus P for simple shear and bisector strain, (d) optimal strain.
Inputs: data/radial_mode*.csv, mirror_onset_hessian.csv, dmi_scan_mirror.csv, mirror_onset_finescan.csv, landau_coupling_summary.csv,
        skx_box6_centres.csv, skx_shear_fine_summary.csv, skx_strain_orientation_summary*.csv"""
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch
from matplotlib.tri import Triangulation
import sys; sys.path.insert(0, 'scripts')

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
fig.savefig('figures/paper_figS1_modes_schematic.png', dpi=200)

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
from dmi_relax import Model as _Model
fig = plt.figure(figsize=(11, 7.0), constrained_layout=True); g5 = fig.add_gridspec(2, 4, height_ratios=[1, 1.35])
zm = np.load('data/dmi_states_mirror.npz')
for k, jca in enumerate((0.45, 0.50, 0.52, 0.535)):
    ax = fig.add_subplot(g5[0, k]); i = int(np.argmin(abs(zm['J_CA'] - jca))); M = _Model(72, (1., 1., jca), 0.4, 0.25); n = M.directors(zm['spins'][i])
    mB = M.sub == 1; w = np.clip(1 - n[mB][:, 2], 0, None) ** 2; c0 = M.pos[mB][np.argmax(w)]
    dp = M.pos - c0; fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); dp = fr @ M.B; near = np.hypot(dp[..., 0], dp[..., 1]) < 10
    mA = near & (M.sub == 0); ax.tripcolor(Triangulation(dp[mA][:, 0], dp[mA][:, 1]), n[mA][:, 2], cmap='RdBu_r', vmin=-1, vmax=1, shading='gouraud', rasterized=True)
    for s_, col, ls in ((0, BLUE, '-'), (2, ORANGE, '--'), (1, GREY, ':')):
        mm = near & (M.sub == s_); ax.tricontour(Triangulation(dp[mm][:, 0], dp[mm][:, 1]), n[mm][:, 2], levels=[0], colors=[col], linestyles=[ls], linewidths=1.8)
    ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'({"abcd"[k]}) $P = {1 - 2 * jca:+.2f}$' + ('   colour $n_z$ of A;\n$n_z = 0$: A —, C - -, B ···' if k == 0 else ''), loc='left', fontsize=9.5)
axs = [fig.add_subplot(g5[1, :2]), fig.add_subplot(g5[1, 2:])]
ax = axs[0]
ax.plot(1 - 2 * ms.J_CA, ms.sep_AC, 'o', color=INK, **MK, label='lattice relaxation (scan)')
for dirn, c, m in (('up', BLUE, 's'), ('down', ORANGE, 'D')):
    g = fs[fs.direction == dirn]; ax.plot(1 - 2 * g.J_CA, g.sep_AC, m, color=c, **MK, label=f'fine scan, $J_{{CA}}$ {"up" if dirn == "up" else "down"}')
Pst = 1 - 2 * 0.483677; Pf = np.linspace(-0.012, Pst, 200)
g = fs[(1 - 2 * fs.J_CA) < Pst - 0.002]; A = np.sum(g.sep_AC * np.sqrt(Pst - (1 - 2 * g.J_CA))) / np.sum(Pst - (1 - 2 * g.J_CA))
ax.plot(Pf, A * np.sqrt(Pst - Pf), color=GREY, lw=1.5, ls='--', label='$s \\propto \\sqrt{P^* - P}$')
ax.axvline(Pst, color=INK2, lw=0.8, ls=':'); ax.text(Pst + 0.004, 1.0, '$P^*$', color=INK2)
ax.set_xlabel('$P$'); ax.set_ylabel('A–C core separation $s$'); ax.invert_xaxis(); ax.legend(fontsize=8); ax.set_title('(e) A–C core separation', loc='left', fontsize=10)
ax = axs[1]
c3d = 0.15                                                        # dimensionless: a = -1, b = 1, c3 = 0.15 (schematic)
x = np.linspace(-1.6, 1.6, 401); X, Y = np.meshgrid(x, x); Aa = np.hypot(X, Y); ph = np.arctan2(Y, X)
E = -Aa ** 2 / 2 - c3d * Aa ** 3 * np.cos(3 * ph) + Aa ** 4 / 4
ax.contourf(X, Y, E, levels=np.linspace(E.min(), 1.0, 22), cmap='Blues_r', extend='max'); ax.contour(X, Y, E, levels=np.linspace(E.min(), 1.0, 22), colors='white', linewidths=0.3)
Am = (3 * c3d + np.sqrt(9 * c3d ** 2 + 4)) / 2; As = (-3 * c3d + np.sqrt(9 * c3d ** 2 + 4)) / 2
for k in range(3):
    ang = 2 * np.pi * k / 3; ax.plot(Am * np.cos(ang), Am * np.sin(ang), 'o', color=ORANGE, **MK)
    ax.plot(As * np.cos(ang + np.pi / 3), As * np.sin(ang + np.pi / 3), 'x', color=INK, ms=7, mew=1.5)
ax.plot(0, 0, '+', color=INK, ms=9, mew=1.5)
ax.set_aspect('equal'); ax.set_xlabel('Re $\\psi/\\psi_0$'); ax.set_ylabel('Im $\\psi/\\psi_0$')
ax.set_title('(f) Landau landscape below the onset (schematic):\n$-\\frac{1}{2}|\\psi|^2 - c_3\\,\\mathrm{Re}\\,\\psi^3 + \\frac{1}{4}|\\psi|^4$; ● minima along bonds, × saddles', loc='left', fontsize=9.5)
fig.savefig('figures/paper_fig5_single_skyrmion_onset.png', dpi=200)

# ---------------- Fig. 6 ----------------
cz = pd.read_csv('data/skx_box6_centres.csv'); cz = cz[(cz.seed == 'rot120') & (np.isclose(cz.P, -0.04))]
s1 = pd.read_csv('data/skx_shear_fine_summary.csv'); bf = pd.read_csv('data/skx_bisector_final.csv')
fig = plt.figure(figsize=(12, 7.2), constrained_layout=True); gs = fig.add_gridspec(2, 2)
from matplotlib.tri import Triangulation
import sys; sys.path.insert(0, 'scripts')
from skx_lattice import RectModel


def texture_panel(ax, pos, sub, S, Bbox, cen0, tiles, title):
    """n_z of the A director (colour), n_z = 0 of A (blue) and C (orange, dashed), shift arrows C -> A (x4) per skyrmion."""
    n = S * np.array([1., -1., 1.])[sub][..., None]; P0, N0, SB = pos.reshape(-1, 2), n.reshape(-1, 3), sub.ravel()
    P = np.concatenate([P0 + i * Bbox[0] + j * Bbox[1] for i in range(tiles) for j in range(tiles)]); N = np.tile(N0, (tiles * tiles, 1)); SBt = np.tile(SB, tiles * tiles)
    for s_, col, ls in ((0, BLUE, '-'), (2, ORANGE, '--')):
        m = SBt == s_; tri = Triangulation(P[m, 0], P[m, 1])
        if s_ == 0: ax.tripcolor(tri, N[m, 2], cmap='RdBu_r', vmin=-1, vmax=1, shading='gouraud', rasterized=True)
        ax.tricontour(tri, N[m, 2], levels=[0], colors=[col], linestyles=[ls], linewidths=1.2)
    Binv = np.linalg.inv(Bbox)
    for c in cen0:
        for i in range(tiles):
            for j in range(tiles):
                cc = c + i * Bbox[0] + j * Bbox[1]; cs = {}
                for s_ in (0, 2):
                    m = SB == s_; dp = P0[m] - cc; fr = dp @ Binv; fr -= np.round(fr); dp = fr @ Bbox; r = np.hypot(*dp.T); w = np.clip(1 - N0[m, 2], 0, None) ** 2 * (r < 8)
                    cs[s_] = cc + (w[:, None] * dp).sum(0) / w.sum()
                mid, sv = 0.5 * (cs[0] + cs[2]), cs[0] - cs[2]; ax.annotate('', mid + 2 * sv, mid - 2 * sv, arrowprops=dict(arrowstyle='->', color=INK, lw=1.4))
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, loc='left', fontsize=9.5)
    for sp in ax.spines.values(): sp.set_visible(False)


z6 = np.load('data/skx_box6_states.npz'); RM = RectModel(108, 108, (1., 1., 0.52), 0.4, 0.25)
c6 = [(i + 0.5) / 6 * RM.B[0] + (j + 0.5) / 6 * RM.B[1] for i in range(6) for j in range(6)]
ax = fig.add_subplot(gs[0, 0]); texture_panel(ax, RM.pos, RM.sub, z6['rot120_P-0.040'], RM.B, c6, 1,
    '(a) rigid lattice, $P = -0.04$: rot120 (colour $n_z$ of A; contours $n_z = 0$ of A —, C - -;\n     arrows: A–C shift, ×4); $\\langle\\psi\\rangle = 0$, the lattice stays hexagonal')
zb = np.load('data/skx_bisector_state.npz'); Bb = zb['B']; cb3 = [(i + 0.5) / 3 * Bb[0] + (j + 0.5) / 3 * Bb[1] for i in range(3) for j in range(3)]
ax = fig.add_subplot(gs[0, 1]); texture_panel(ax, zb['pos'], zb['sub'], zb['S'], Bb, cb3, 2,
    '(b) the same $P$, box stretched along the bisector ($|\\varepsilon| = 0.111$):\n     all shifts along one bond, $\\langle\\psi\\rangle \\neq 0$')
ax = fig.add_subplot(gs[1, 0])
for h, c in ((0.25, BLUE), (0.35, ORANGE)):
    g = s1[s1.h == h]; ax.plot(g.P, g.E_star * 1e4, 'o--', color=c, lw=1.5, mfc='white', mew=1.5, ms=6, label=f'$h = {h}$, simple shear')
    o = bf[(bf.h == h) & (bf.P >= -0.06)].sort_values('P'); ax.plot(o.P, o.E_star_fixedC * 1e4, 'o-', color=c, lw=2, **MK, label=f'$h = {h}$, bisector strain')
ax.axhline(0, color=INK2, lw=0.6); ax.axhspan(-1, 1, color='#efefef', zorder=0); ax.text(0.019, 1.4, 'resolution', fontsize=8, color=INK2)
for Ps, c in ((0.03, BLUE), (0.04, ORANGE)): ax.axvline(Ps, color=c, lw=0.8, ls=':')
ax.set_xlim(0.045, -0.065); ax.set_ylim(-60, 8); ax.set_xlabel('$P$'); ax.set_ylabel('$E^*$  ($10^{-4}$ per skyrmion)'); ax.legend(fontsize=8, loc='lower left')
ax.set_title('(c) aligned + strained minus rigid lattice; dotted: onset of the shift $P_s$', loc='left', fontsize=9.5)
ax = fig.add_subplot(gs[1, 1])
for h, c in ((0.25, BLUE), (0.35, ORANGE)):
    g = s1[(s1.h == h) & (s1.E_star < 0)]; ax.plot(g.P, g.gamma_opt, 'o--', color=c, lw=1.5, mfc='white', mew=1.5, ms=6, label=f'$h = {h}$, simple shear $\\gamma^*$')
    o = bf[(bf.h == h) & (bf.E_star_fixedC < 0)].sort_values('P'); ax.plot(o.P, o.eps_fixedC, 'o-', color=c, lw=2, **MK, label=f'$h = {h}$, bisector $|\\varepsilon^*|$')
ax.set_xlim(0.045, -0.085); ax.set_xlabel('$P$'); ax.set_ylabel('optimal strain'); ax.legend(fontsize=8); ax.set_title('(d) size of the spontaneous strain', loc='left', fontsize=9.5)
fig.savefig('figures/paper_fig6_ferroelastic_lattice.png', dpi=200)
