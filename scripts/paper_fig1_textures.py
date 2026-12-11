"""Companion paper, figure 1 (detailed version): how the three-sublattice skyrmion is built and how its A and C parts overlap.
Relaxed single skyrmions on the 72 x 72 lattice, d = 0.4, h = 0.25 (data/dmi_states_mirror.npz, dmi_states_generic.npz):
  symmetric   J_CA = 0.45 on the mirror line (P = +0.10)
  shifted     J_CA = 0.535 on the mirror line (P = -0.07, A-C separation 2.1)
  off-mirror  J_BC = 0.70, J_CA = 0.332 (delta = 0.18): radius difference
(a) spins near the core of the symmetric skyrmion: in-plane arrows, colour S_z, marker = sublattice;
(b)-(d) sublattice directors n_A, n_B = -S_B, n_C of the symmetric skyrmion (colour n_z, arrows in-plane part) with the skyrmion number of each,
    computed from solid angles on that sublattice's own triangular lattice;
(e)-(g) n_z = 0 contours of the three directors: symmetric (cores coincide), shifted (A and C move apart along psi), off-mirror (A and C differ in size);
(h) ring average of the A-C misalignment |n_A x n_C| for the three skyrmions: a ring at the wall for the size difference, the whole core for the shift.
Run from the repository root; writes figures/paper_fig1_textures.png"""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import sys; sys.path.insert(0, 'scripts')
from dmi_relax import Model, a1, a2
from dmi_scan import common_point_fields

BLUE, ORANGE, GREY, INK, INK2 = '#257de0', '#f47230', '#8c8c8c', '#191919', '#666666'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
L, d, h = 72, 0.4, 0.25


def load(fname, jca, J):
    z = np.load(fname); k = int(np.argmin(abs(z['J_CA'] - jca))); M = Model(L, J + (z['J_CA'][k],), d, h); return M, z['spins'][k]


def centre(M, S, s):
    n = M.directors(S); m = M.sub == s; w = np.clip(1 - n[m][:, 2], 0, None) ** 2; p = M.pos[m]; p0 = p[np.argmax(w)]
    dp = M_min(M, p - p0); return p0 + (w[:, None] * dp).sum(0) / w.sum()


def M_min(M, dp):
    fr = dp @ np.linalg.inv(M.B); fr -= np.round(fr); return fr @ M.B


def skyrmion_number(M, S, s):
    """Berg-Luscher solid angles on the triangular lattice of sublattice s (steps u1 = a1 + a2, u2 = 2 a1 - a2)."""
    n = M.directors(S); sh = lambda v, di, dj: np.roll(v, (-di, -dj), (0, 1))
    def omega(n1, n2, n3):
        num = np.einsum('...i,...i', n1, np.cross(n2, n3)); den = 1 + np.einsum('...i,...i', n1, n2) + np.einsum('...i,...i', n2, n3) + np.einsum('...i,...i', n3, n1)
        return 2 * np.arctan2(num, den)
    n0, nu1, nu2, nu12 = n, sh(n, 1, 1), sh(n, 2, -1), sh(n, 3, 0)
    tot = omega(n0, nu2, nu1) + omega(nu2, nu12, nu1); return tot[M.sub == s].sum() / (4 * np.pi)


def local(M, S, c, R):
    dp = M_min(M, M.pos - c); m = np.hypot(dp[..., 0], dp[..., 1]) < R; return dp, m


Ms, Ss = load('data/dmi_states_mirror.npz', 0.45, (1., 1.))
Mx, Sx = load('data/dmi_states_mirror.npz', 0.535, (1., 1.))
Mg, Sg = load('data/dmi_states_generic.npz', 0.332, (1., 0.7))
cs = centre(Ms, Ss, 1)

fig = plt.figure(figsize=(13.5, 7.4), constrained_layout=True); gs = fig.add_gridspec(2, 4)
# (a) spins
ax = fig.add_subplot(gs[0, 0]); dp, m = local(Ms, Ss, cs, 5.6)
mk = {0: 'o', 1: 's', 2: '^'}
for s in range(3):
    mm = m & (Ms.sub == s); P = dp[mm]; v = Ss[mm]
    ax.scatter(P[:, 0], P[:, 1], c=v[:, 2], cmap='RdBu_r', vmin=-1, vmax=1, marker=mk[s], s=95, edgecolors=INK2, linewidths=0.5, zorder=2)
    ax.quiver(P[:, 0], P[:, 1], v[:, 0], v[:, 1], color=INK, scale=1.6, scale_units='xy', width=0.008, headwidth=3.5, pivot='mid', zorder=3)
ax.set_aspect('equal'); ax.set_xlim(-5.6, 5.6); ax.set_ylim(-5.6, 5.6); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('(a) spins near the core (symmetric)\n○ A   □ B (hub)   △ C;  colour $S_z$', loc='left', fontsize=9.5)
# (b)-(d) directors
for k, (s, name) in enumerate(((0, 'A'), (1, 'B'), (2, 'C'))):
    ax = fig.add_subplot(gs[0, k + 1]); n = Ms.directors(Ss); dp, m = local(Ms, Ss, cs, 13); mm = m & (Ms.sub == s); P = dp[mm]; v = n[mm]
    tri = Triangulation(P[:, 0], P[:, 1]); tc = ax.tripcolor(tri, v[:, 2], cmap='RdBu_r', vmin=-1, vmax=1, shading='gouraud')
    sel = np.hypot(P[:, 0], P[:, 1]) < 9
    ax.quiver(P[sel, 0], P[sel, 1], v[sel, 0], v[sel, 1], color=INK, scale=1.0, scale_units='xy', width=0.005, pivot='mid')
    Q = skyrmion_number(Ms, Ss, s); lab = '$n_B = -S_B$' if s == 1 else f'$n_{name}$'
    ax.set_aspect('equal'); ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'({"bcd"[k]}) sublattice {name}: {lab}\nskyrmion number $Q_{name}$ = {Q:+.0f}', loc='left', fontsize=9.5)
cb = fig.colorbar(tc, ax=ax, shrink=0.8, pad=0.02); cb.set_label('$n_z$')
# (e)-(g) contours
cases = [(Ms, Ss, '(e) symmetric, $P = +0.10$: cores coincide\n($A_1$)'), (Mx, Sx, '(f) shifted, $P = -0.07$: A and C move apart\n($E_2$, order parameter $\\psi$)'),
         (Mg, Sg, '(g) off the mirror line, $\\delta = 0.18$:\nA and C differ in size ($B$ → $A_1$ of $C_{3v}$)')]
for k, (M, S, t) in enumerate(cases):
    ax = fig.add_subplot(gs[1, k]); n = M.directors(S); c0 = centre(M, S, 1)
    for s, col, ls, lw in ((0, BLUE, '-', 2.2), (2, ORANGE, '--', 2.2), (1, GREY, ':', 1.6)):
        dp, m = local(M, S, c0, 13); mm = m & (M.sub == s); P = dp[mm]
        ax.tricontour(Triangulation(P[:, 0], P[:, 1]), n[mm][:, 2], levels=[0], colors=[col], linestyles=[ls], linewidths=lw)
        cc = M_min(M, centre(M, S, s)[None] - c0)[0]; ax.plot(*cc, 'o' if s != 1 else 'x', color=col, ms=6, mec='white' if s != 1 else col)
    if k == 1:
        cA = M_min(M, centre(M, S, 0)[None] - c0)[0]; cC = M_min(M, centre(M, S, 2)[None] - c0)[0]
        ax.annotate('', cA, cC, arrowprops=dict(arrowstyle='->', color=INK, lw=1.5)); ax.text(*(0.5 * (cA + cC) + np.array([0.3, 0.8])), '$\\mathbf{s}$', fontsize=11)
        ax.text(-7.6, -7.6, 'both parts also turn elliptic:\nthe $\\psi\\psi q$ coupling', fontsize=8, color=INK2)
    ax.set_aspect('equal'); ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, loc='left', fontsize=9.5)
    if k == 0:
        for col, ls, lab in ((BLUE, '-', 'A'), (ORANGE, '--', 'C'), (GREY, ':', 'B')): ax.plot([], [], ls, color=col, lw=2, label=f'$n_z = 0$ of {lab}')
        ax.legend(fontsize=8, loc='lower left', frameon=False)
# (h) where A and C disagree: |n_A x n_C| averaged on rings
ax = fig.add_subplot(gs[1, 3])
for M, S, col, ls, lab in ((Ms, Ss, GREY, ':', 'symmetric (e)'), (Mg, Sg, BLUE, '-', 'off-mirror, size (g)'), (Mx, Sx, ORANGE, '--', 'shifted (f)')):
    pB, nB, ab, cbv = common_point_fields(M, S); c0 = centre(M, S, 1); r = np.hypot(*M_min(M, pB - c0).T); kap = np.linalg.norm(np.cross(ab, cbv), axis=-1)
    edges = np.arange(0, 16.5, 1.0); prof = [kap[(r >= a) & (r < a + 1)].mean() for a in edges[:-1]]
    R0 = np.sqrt((M.directors(S)[..., 2][M.sub == 0] < 0).sum() * 3 * np.sqrt(3) / 2 / np.pi)
    ax.plot(edges[:-1] + 0.5, prof, ls, color=col, lw=2, label=lab); ax.axvline(R0, color=col, lw=0.8, ls=ls, alpha=0.6)
ax.set_xlabel('distance from the B core $r$'); ax.set_ylabel('ring average of $|n_A \\times n_C|$'); ax.set_xlim(0, 16); ax.set_ylim(0, 0.95)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.legend(fontsize=8, frameon=False)
ax.set_title('(h) where A and C disagree; thin lines: radius of A\nsize difference: a ring at the wall; shift: the whole core', loc='left', fontsize=9.5)
fig.savefig('figures/paper_fig1_textures.png', dpi=200)
print({s: round(skyrmion_number(Ms, Ss, s), 3) for s in range(3)}, {s: round(skyrmion_number(Mx, Sx, s), 3) for s in range(3)})
