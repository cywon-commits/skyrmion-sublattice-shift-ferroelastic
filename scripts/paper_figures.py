"""All figures of the companion paper at their final printed size (style: fig_style.py).
    python3 scripts/paper_figures.py            # every figure
    python3 scripts/paper_figures.py 1 6        # chosen figures (1-6, S1)
    python3 scripts/paper_figures.py --alt-colours 2 4 6   # preview of the alternative colour rule (files *_altcol)
Run from the repository root. Inputs: data/ (see README section 17); outputs figures/paper_fig*.pdf and .png.
Fig. 1 two columns: relaxed single skyrmion; sublattice directors; overlap of A, B, C in the symmetric, shifted and off-mirror skyrmion.
Fig. 2 one column: (delta, P) diagram, d = 0.4, h = 0.25.     Fig. 3 one column: P*/d^2 versus b.
Fig. 4 two columns: (n, phi) continuum versus lattice.          Fig. 5 two columns: single skyrmion across the onset; Landau landscape.
Fig. 6 two columns: skyrmion lattice: staggered and aligned textures; E* and optimal strain.   Fig. S1 two columns: mode schematic."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from fig_style import plt, COL1, COL2, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, GREY, INK, INK2, MK, label, save
from matplotlib.tri import Triangulation
from matplotlib.patches import Ellipse, Circle

ALT = '--alt-colours' in sys.argv
# colour of two-member series that are not sublattices (field values, method pairs). Current rule reuses BLUE/ORANGE;
# the alternative keeps BLUE/ORANGE/GREY for sublattices A/C/B only.
S1, S2 = (INK, GREEN) if ALT else (BLUE, ORANGE)
SUF = '_altcol' if ALT else ''
CMAP = 'RdBu_r'


# ---------------------------------------------------------------- helpers for spin textures
def mmin(B, dp):
    fr = dp @ np.linalg.inv(B); fr -= np.round(fr); return fr @ B


def load_single(fname, jca, J):
    from dmi_relax import Model
    z = np.load(fname); k = int(np.argmin(abs(z['J_CA'] - jca))); M = Model(72, J + (float(z['J_CA'][k]),), 0.4, 0.25); return M, z['spins'][k]


def centre(M, S, s):
    n = M.directors(S); m = M.sub == s; w = np.clip(1 - n[m][:, 2], 0, None) ** 2; p = M.pos[m]; p0 = p[np.argmax(w)]
    dp = mmin(M.B, p - p0); return p0 + (w[:, None] * dp).sum(0) / w.sum()


def skyrmion_number(M, S, s):
    n = M.directors(S); sh = lambda v, di, dj: np.roll(v, (-di, -dj), (0, 1))
    def om(n1, n2, n3):
        num = np.einsum('...i,...i', n1, np.cross(n2, n3)); den = 1 + (n1 * n2).sum(-1) + (n2 * n3).sum(-1) + (n3 * n1).sum(-1); return 2 * np.arctan2(num, den)
    tot = om(n, sh(n, 2, -1), sh(n, 1, 1)) + om(sh(n, 2, -1), sh(n, 3, 0), sh(n, 1, 1)); return tot[M.sub == s].sum() / (4 * np.pi)


def contours(ax, M, S, R=13, sub=(0, 2, 1), lw=1.2):
    n = M.directors(S); c0 = centre(M, S, 1); dp = mmin(M.B, M.pos - c0); near = np.hypot(dp[..., 0], dp[..., 1]) < R
    for s in sub:
        col, ls = {0: (BLUE, '-'), 2: (ORANGE, '--'), 1: (GREY, ':')}[s]; mm = near & (M.sub == s)
        ax.tricontour(Triangulation(dp[mm][:, 0], dp[mm][:, 1]), n[mm][:, 2], levels=[0], colors=[col], linestyles=[ls], linewidths=lw)
    return c0, dp, near, n


def colour_A(ax, dp, near, n, M):
    mA = near & (M.sub == 0)
    return ax.tripcolor(Triangulation(dp[mA][:, 0], dp[mA][:, 1]), n[mA][:, 2], cmap=CMAP, vmin=-1, vmax=1, shading='gouraud', rasterized=True)


def square(ax, r):
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


# ---------------------------------------------------------------- Fig. 1
def fig1():
    from dmi_scan import common_point_fields
    Ms, Ss = load_single('data/dmi_states_mirror.npz', 0.45, (1., 1.)); Mx, Sx = load_single('data/dmi_states_mirror.npz', 0.535, (1., 1.))
    Mg, Sg = load_single('data/dmi_states_generic.npz', 0.332, (1., 0.7)); cs = centre(Ms, Ss, 1)
    fig = plt.figure(figsize=(COL2, 3.75)); gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06])
    ax = fig.add_subplot(gs[0, 0]); dp = mmin(Ms.B, Ms.pos - cs); m = np.hypot(dp[..., 0], dp[..., 1]) < 4.6
    for s, mk in ((0, 'o'), (1, 's'), (2, '^')):
        mm = m & (Ms.sub == s); P = dp[mm]; v = Ss[mm]
        ax.scatter(P[:, 0], P[:, 1], c=v[:, 2], cmap=CMAP, vmin=-1, vmax=1, marker=mk, s=26, edgecolors=INK2, linewidths=0.3, zorder=2)
        ax.quiver(P[:, 0], P[:, 1], v[:, 0], v[:, 1], color=INK, scale=1.5, scale_units='xy', width=0.009, headwidth=3.5, headlength=3.5, pivot='mid', zorder=3)
    square(ax, 4.6); label(ax, 'a', 'spins: ○ A, □ B, △ C')
    for k, s in enumerate((0, 1, 2)):
        ax = fig.add_subplot(gs[0, k + 1]); n = Ms.directors(Ss); mm = (np.hypot(dp[..., 0], dp[..., 1]) < 12) & (Ms.sub == s); P = dp[mm]; v = n[mm]
        tc = ax.tripcolor(Triangulation(P[:, 0], P[:, 1]), v[:, 2], cmap=CMAP, vmin=-1, vmax=1, shading='gouraud', rasterized=True)
        sel = (np.hypot(P[:, 0], P[:, 1]) < 9) & (np.arange(len(P)) % 2 == 0)
        ax.quiver(P[sel, 0], P[sel, 1], v[sel, 0], v[sel, 1], color=INK, scale=0.75, scale_units='xy', width=0.008, headwidth=3.5, headlength=3.5, pivot='mid')
        square(ax, 10.5); nm = 'ABC'[s]; label(ax, 'bcd'[k], f'$\\mathbf{{n}}_{nm}$' + (' $= -\\mathbf{S}_B$' if s == 1 else '') + f',  $Q_{nm} = {skyrmion_number(Ms, Ss, s):+.0f}$')
    cb = fig.colorbar(tc, cax=fig.add_subplot(gs[0, 4]), ticks=[-1, 0, 1]); cb.set_label('$n_z$, $S_z$', labelpad=1); cb.ax.tick_params(length=2)
    titles = ('symmetric', 'shifted: A, C apart', 'off mirror: sizes')
    for k, (M, S) in enumerate(((Ms, Ss), (Mx, Sx), (Mg, Sg))):
        ax = fig.add_subplot(gs[1, k]); c0, *_ = contours(ax, M, S)
        for s, col in ((0, BLUE), (2, ORANGE), (1, GREY)):
            cc = mmin(M.B, centre(M, S, s)[None] - c0)[0]; ax.plot(*cc, 'o' if s != 1 else 'x', color=col, ms=3.5, mec='white' if s != 1 else col, mew=0.6)
        if k == 1:
            cA = mmin(M.B, centre(M, S, 0)[None] - c0)[0]; cC = mmin(M.B, centre(M, S, 2)[None] - c0)[0]
            ax.annotate('', cA, cC, arrowprops=dict(arrowstyle='->', color=INK, lw=0.9, shrinkA=0, shrinkB=0)); ax.text(*(0.5 * (cA + cC) + [0.4, 0.6]), '$\\mathbf{s}$')
        square(ax, 7.5); label(ax, 'efg'[k], titles[k])
        if k == 0:
            for col, ls, lab in ((BLUE, '-', 'A'), (ORANGE, '--', 'C'), (GREY, ':', 'B')): ax.plot([], [], ls, color=col, lw=1.2, label=f'$n_z = 0$ of {lab}')
            ax.legend(loc='lower center', ncol=3, columnspacing=0.6, handlelength=1.4, fontsize=6.5, bbox_to_anchor=(0.5, -0.08))
    ax = fig.add_subplot(gs[1, 3:])
    for M, S, col, ls, lab in ((Ms, Ss, GREY, ':', '(e) symmetric'), (Mx, Sx, ORANGE, '--', '(f) shifted'), (Mg, Sg, BLUE, '-', '(g) off mirror')):
        pB, nB, ab, cbv = common_point_fields(M, S); c0 = centre(M, S, 1); r = np.hypot(*mmin(M.B, pB - c0).T); kap = np.linalg.norm(np.cross(ab, cbv), axis=-1)
        e = np.arange(0, 16, 1.0); ax.plot(e + 0.5, [kap[(r >= a) & (r < a + 1)].mean() for a in e], ls, color=col, label=lab)
    ax.set_xlabel('distance from the core, $r$ ($a$)'); ax.set_ylabel('$\\langle|\\mathbf{n}_A \\times \\mathbf{n}_C|\\rangle_{\\rm ring}$')
    ax.set_xlim(0, 16); ax.set_ylim(0, 0.95); ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.8)); label(ax, 'h', 'where A and C disagree')
    save(fig, 'paper_fig1_textures')


# ---------------------------------------------------------------- Fig. 2
def fig2():
    on = pd.read_csv('data/generic_onset_summary.csv', skiprows=1); on = on[(on.d == 0.4) & (on.h == 0.25)]
    cont = np.array(on[on.status == 'onset'][['delta', 'P_star']].values.tolist() + [[0.07, 0.0]]); Pb = on[['delta', 'P_bulk']].values
    st = pd.read_csv('data/generic_followup_stripout.csv'); st = st[st.h == 0.25]; stripe = []
    for dl, g in st.groupby('delta'):
        g = g.sort_values('P', ascending=False); k = np.argmax(g.aspect.values > 2); stripe.append((dl, 0.5 * (g.P.values[k - 1] + g.P.values[k])))
    stripe = np.array(stripe); fo = np.array([[0.07, 0.0], [0.075, -0.01], [0.08, -0.035]]); fe = np.array([0, 0.01, 0.005]); de = 0.0825
    fig, ax = plt.subplots(figsize=(COL1, 2.7))
    ax.fill_between([0, 0.11], -0.1, Pb[:, 1].max(), color='#efefef', zorder=0, lw=0)
    ax.plot(Pb[:, 0], Pb[:, 1], color=GREY, lw=1); ax.text(0.003, -0.094, 'non-collinear ($P < P_b$)', color=INK2, fontsize=7)
    ax.plot(stripe[:, 0], stripe[:, 1], color=GREY, lw=1, ls='--'); ax.text(0.003, -0.066, 'stripe instability', color=INK2, fontsize=7)
    ax.plot(cont[:, 0], cont[:, 1], 'o-', color=S1, **MK, label='continuous onset', zorder=3)
    ax.errorbar(fo[:, 0], fo[:, 1], yerr=fe, fmt='s', color=S2, capsize=2, elinewidth=0.8, zorder=3, label='first order', **MK)
    ax.plot(np.r_[fo[:, 0], de, de], np.r_[fo[:, 1], -0.040, -0.072], color=S2, zorder=2)
    ax.text(0.004, 0.022, 'symmetric', fontsize=7.5); ax.text(0.004, -0.03, 'shifted ($\\psi \\neq 0$)', fontsize=7.5); ax.text(0.086, -0.02, 'symmetric', fontsize=7.5, rotation=90)
    ax.annotate('$\\delta_t$', (0.07, 0.0), (0.056, 0.03), fontsize=7.5, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
    ax.annotate('$\\delta_e$', (de, -0.06), (0.095, -0.05), fontsize=7.5, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
    ax.axhline(0, color=INK2, lw=0.5, ls=':'); ax.set_xlim(0, 0.11); ax.set_ylim(-0.1, 0.06)
    ax.set_xlabel('$\\delta = (J_{AB}-J_{BC})/(J_{AB}+J_{BC})$'); ax.set_ylabel('$P$ ($J^2$)')
    sec = ax.secondary_xaxis('top', functions=(lambda x: x / 0.4, lambda x: x * 0.4)); sec.set_xlabel('$\\delta/d$', labelpad=2)
    ax.legend(loc='upper right', borderaxespad=0.2)
    save(fig, 'paper_fig2_phase_diagram' + SUF)


# ---------------------------------------------------------------- Fig. 3
def fig3():
    import matplotlib.ticker as mt
    r = pd.read_csv('data/radial_mode.csv', skiprows=1); bp = pd.read_csv('data/radial_mode_bp.csv', skiprows=1)
    hs = pd.read_csv('data/mirror_onset_hessian.csv', skiprows=1).drop_duplicates(['d', 'h'])
    fig, ax = plt.subplots(figsize=(COL1, 2.6)); u = r[r.kind == 'universal']
    ax.plot(u.b, u.P_star_over_d2, '-', color=INK, label='continuum, $d \\to 0$'); ax.plot(bp.b, bp.P_BP, '--', color=INK2, label='Belavin–Polyakov profile')
    sc = r[r.kind == 'self-consistent']; ax.plot(sc.b, sc.P_star_over_d2, 's', color=INK, mfc='white', ms=4, mew=0.8, label='continuum, finite $d$')
    mk = {0.3: '^', 0.4: 'o', 0.5: 'D'}
    for _, q in hs.iterrows():
        b = q.h / q.d ** 2
        if q.d == 0.3: ax.annotate('', (b, 0.25), (b, 0.29), arrowprops=dict(arrowstyle='->', color=AQUA, lw=0.8)); ax.plot(b, 0.29, '_', color=AQUA, ms=7, mew=1.2); continue
        ax.plot(b, (1 - 2 * q.J_star) / q.d ** 2, mk[q.d], color=AQUA, **MK)
    for d_, m_ in mk.items(): ax.plot([], [], m_, color=AQUA, **MK, label=f'lattice, $d = {d_}$' + (' (bound)' if d_ == 0.3 else ''))
    ax.set_xscale('log'); ax.set_xticks([1.3, 2, 3, 5, 8, 16]); ax.xaxis.set_major_formatter(mt.FormatStrFormatter('%g')); ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel('$b = h/d^2$'); ax.set_ylabel('$P^*/d^2$'); ax.set_ylim(0.1, 0.5); ax.legend(loc='upper left', fontsize=6.5)
    save(fig, 'paper_fig3_threshold_scaling')


# ---------------------------------------------------------------- Fig. 4
def fig4():
    on = pd.read_csv('data/generic_onset_summary.csv', skiprows=1); on = on[(on.d == 0.4) & (on.h == 0.25)]
    cont = np.array(on[on.status == 'onset'][['delta', 'P_star']].values.tolist() + [[0.07, 0.0]])
    cc = pd.read_csv('data/onset_curves_continuum.csv').dropna(); ts = pd.read_csv('data/threshold_shift_check.csv')
    lat_b = np.array([[0, 4.2], [0.02, 4.2], [0.04, 4.7], [0.06, 2.8], [0.07, 0.65]]); lat_e = np.array([0, 0, 0, 0, 0.25])
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.2)); lab = {'continuum': ('bare continuum', S2, '--'), 'continuum + doublet offset': ('continuum + $\\Delta P_{\\rm hyb}$', S1, '-')}
    for m, g in cc.groupby('model'):
        l, c, ls = lab[m]; axs[0].plot(g.delta, g.P_star, ls, color=c, label=l); axs[1].plot(g.delta, g.beff / g.beff.iloc[0], ls, color=c, label=l)
    axs[0].plot(cont[:, 0], cont[:, 1], 'o', color=INK, **MK, label='lattice', zorder=3); axs[0].axhline(0, color=INK2, lw=0.5, ls=':')
    axs[1].errorbar(lat_b[:, 0], lat_b[:, 1] / 4.2, yerr=lat_e / 4.2, fmt='o', color=INK, capsize=2, elinewidth=0.8, label='lattice', zorder=3, **MK); axs[1].axhline(0, color=INK2, lw=0.5, ls=':')
    for m, (l, c, ls) in lab.items():
        g = ts[ts.model == m]; axs[2].plot(g.delta, g.phi1_over_delta, ls + 'o', color=c, label=l, **MK)
    g = ts[ts.model == 'continuum']; axs[2].plot(g.delta, g.phi1_lattice, 'o', color=INK, label='lattice', zorder=3, **MK)
    for a, t, yl in zip(axs, 'abc', ('onset $P^*$ ($J^2$)', '$b_{\\rm eff}/b_{\\rm eff}(0)$ at onset', '$\\phi_1^{\\max}/\\delta$ at onset')):
        a.set_xlabel('$\\delta$'); a.set_ylabel(yl); label(a, t)
    axs[2].set_ylim(0, 4); axs[0].legend(loc='lower left', fontsize=6.5)
    save(fig, 'paper_fig4_effective_vs_lattice' + SUF)


# ---------------------------------------------------------------- Fig. 5
def fig5():
    fig = plt.figure(figsize=(COL2, 4.3)); g5 = fig.add_gridspec(2, 5, height_ratios=[1, 1.45], width_ratios=[1, 1, 1, 1, 0.06])
    for k, jca in enumerate((0.45, 0.50, 0.52, 0.535)):
        ax = fig.add_subplot(g5[0, k]); M, S = load_single('data/dmi_states_mirror.npz', jca, (1., 1.)); c0, dp, near, n = contours(ax, M, S, R=10, lw=1.1)
        tc = colour_A(ax, dp, near, n, M); square(ax, 7.5); label(ax, 'abcd'[k], f'$P = {1 - 2 * jca:+.2f}$')
    cb = fig.colorbar(tc, cax=fig.add_subplot(g5[0, 4]), ticks=[-1, 0, 1]); cb.set_label('$n_z$ of A', labelpad=1)
    ms = pd.read_csv('data/dmi_scan_mirror.csv', comment='#'); ms = ms[ms.J_CA <= 0.535]; fs = pd.read_csv('data/mirror_onset_finescan.csv', skiprows=1)
    ax = fig.add_subplot(g5[1, :2]); ax.plot(1 - 2 * ms.J_CA, ms.sep_AC, 'o', color=INK, **MK, label='lattice relaxation')
    g = fs[fs.direction == 'down']; ax.plot(1 - 2 * g.J_CA, g.sep_AC, 'D', color=AQUA, **MK, label='fine scan')
    Pst = 1 - 2 * 0.483677; gg = fs[(1 - 2 * fs.J_CA) < Pst - 0.002]; A = np.sum(gg.sep_AC * np.sqrt(Pst - (1 - 2 * gg.J_CA))) / np.sum(Pst - (1 - 2 * gg.J_CA))
    Pf = np.linspace(-0.012, Pst, 200); ax.plot(Pf, A * np.sqrt(Pst - Pf), color=INK2, ls='--', label='$\\propto\\sqrt{P^* - P}$')
    ax.axvline(Pst, color=INK2, lw=0.5, ls=':'); ax.text(Pst + 0.004, 1.0, '$P^*$', color=INK2)
    ax.set_xlabel('$P$ ($J^2$)'); ax.set_ylabel('A–C core separation $s$ ($a$)'); ax.invert_xaxis(); ax.legend(loc='upper left'); label(ax, 'e')
    ax = fig.add_subplot(g5[1, 2:4]); c3 = 0.15; x = np.linspace(-1.6, 1.6, 401); X, Y = np.meshgrid(x, x); Aa = np.hypot(X, Y); ph = np.arctan2(Y, X)
    E = -Aa ** 2 / 2 - c3 * Aa ** 3 * np.cos(3 * ph) + Aa ** 4 / 4; lev = np.linspace(E.min(), 1.0, 22)
    ax.contourf(X, Y, E, levels=lev, cmap='Blues_r', extend='max'); ax.contour(X, Y, E, levels=lev, colors='white', linewidths=0.25)
    Am = (3 * c3 + np.sqrt(9 * c3 ** 2 + 4)) / 2; As = (-3 * c3 + np.sqrt(9 * c3 ** 2 + 4)) / 2
    for k in range(3):
        a = 2 * np.pi * k / 3; ax.plot(Am * np.cos(a), Am * np.sin(a), 'o', color=YELLOW, ms=5, mec=INK, mew=0.6)
        ax.plot(As * np.cos(a + np.pi / 3), As * np.sin(a + np.pi / 3), 'x', color=INK, ms=5, mew=1)
    ax.plot(0, 0, '+', color=INK, ms=6, mew=1); ax.set_aspect('equal'); ax.set_xlabel('Re $\\psi/\\psi_0$'); ax.set_ylabel('Im $\\psi/\\psi_0$')
    label(ax, 'f', 'Landau landscape, $a < 0$ (schematic)')
    save(fig, 'paper_fig5_single_skyrmion_onset')


# ---------------------------------------------------------------- Fig. 6
def texture_panel(ax, pos, sub, S, Bbox, cen0, tiles):
    n = S * np.array([1., -1., 1.])[sub][..., None]; P0, N0, SB = pos.reshape(-1, 2), n.reshape(-1, 3), sub.ravel()
    P = np.concatenate([P0 + i * Bbox[0] + j * Bbox[1] for i in range(tiles) for j in range(tiles)]); N = np.tile(N0, (tiles * tiles, 1)); SBt = np.tile(SB, tiles * tiles)
    for s_, col, ls in ((0, BLUE, '-'), (2, ORANGE, '--')):
        m = SBt == s_; tri = Triangulation(P[m, 0], P[m, 1])
        if s_ == 0: tc = ax.tripcolor(tri, N[m, 2], cmap=CMAP, vmin=-1, vmax=1, shading='gouraud', rasterized=True)
        ax.tricontour(tri, N[m, 2], levels=[0], colors=[col], linestyles=[ls], linewidths=0.7)
    Binv = np.linalg.inv(Bbox)
    for c in cen0:
        for i in range(tiles):
            for j in range(tiles):
                cc = c + i * Bbox[0] + j * Bbox[1]; cs = {}
                for s_ in (0, 2):
                    m = SB == s_; dp = P0[m] - cc; fr = dp @ Binv; fr -= np.round(fr); dp = fr @ Bbox; w = np.clip(1 - N0[m, 2], 0, None) ** 2 * (np.hypot(*dp.T) < 8)
                    cs[s_] = cc + (w[:, None] * dp).sum(0) / w.sum()
                mid, sv = 0.5 * (cs[0] + cs[2]), cs[0] - cs[2]; ax.annotate('', mid + 2 * sv, mid - 2 * sv, arrowprops=dict(arrowstyle='->', color=INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    return tc


def fig6():
    from skx_lattice import RectModel
    s1 = pd.read_csv('data/skx_shear_fine_summary.csv'); bf = pd.read_csv('data/skx_bisector_final.csv')
    fig = plt.figure(figsize=(COL2, 4.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1, 1, 0.04])
    z6 = np.load('data/skx_box6_states.npz'); RM = RectModel(108, 108, (1., 1., 0.52), 0.4, 0.25)
    c6 = [(i + 0.5) / 6 * RM.B[0] + (j + 0.5) / 6 * RM.B[1] for i in range(6) for j in range(6)]
    ax = fig.add_subplot(gs[0, 0]); texture_panel(ax, RM.pos, RM.sub, z6['rot120_P-0.040'], RM.B, c6, 1); label(ax, 'a', 'rigid lattice: staggered shifts, $\\langle\\psi\\rangle = 0$')
    zb = np.load('data/skx_bisector_state.npz'); Bb = zb['B']; cb3 = [(i + 0.5) / 3 * Bb[0] + (j + 0.5) / 3 * Bb[1] for i in range(3) for j in range(3)]
    ax = fig.add_subplot(gs[0, 1]); tc = texture_panel(ax, zb['pos'], zb['sub'], zb['S'], Bb, cb3, 2); label(ax, 'b', 'strained along the bisector: aligned shifts')
    cb = fig.colorbar(tc, cax=fig.add_subplot(gs[0, 2]), ticks=[-1, 0, 1]); cb.set_label('$n_z$ of A', labelpad=1)
    ax = fig.add_subplot(gs[1, 0])
    for h, c in ((0.25, S1), (0.35, S2)):
        g = s1[(s1.h == h) & (s1.P >= -0.065)]; ax.plot(g.P, g.E_star * 1e4, 'o--', color=c, mfc='white', ms=4, mew=0.8, lw=0.9, label=f'$h = {h}$, simple shear')
        o = bf[(bf.h == h) & (bf.P >= -0.065)].sort_values('P'); ax.plot(o.P, o.E_star_fixedC * 1e4, 'o-', color=c, **MK, label=f'$h = {h}$, bisector')
    ax.axhline(0, color=INK2, lw=0.5); ax.axhspan(-1, 1, color='#e6e6e6', zorder=0, lw=0); ax.text(-0.064, 1.6, 'resolution', fontsize=6.5, color=INK2, ha='right')
    for Ps, c in ((0.03, S1), (0.04, S2)): ax.axvline(Ps, color=c, lw=0.6, ls=':')
    ax.set_xlim(0.046, -0.066); ax.set_ylim(-62, 6); ax.set_xlabel('$P$ ($J^2$)'); ax.set_ylabel('$E^*$ ($10^{-4}J$ per skyrmion)')
    label(ax, 'c', 'strained and aligned minus rigid; dotted: $P_s$')
    ax = fig.add_subplot(gs[1, 1:])
    for h, c in ((0.25, S1), (0.35, S2)):
        g = s1[(s1.h == h) & (s1.E_star < 0)]; ax.plot(g.P, g.gamma_opt, 'o--', color=c, mfc='white', ms=4, mew=0.8, lw=0.9, label=f'$h = {h}$, simple shear')
        o = bf[(bf.h == h) & (bf.E_star_fixedC < 0)].sort_values('P'); ax.plot(o.P, o.eps_fixedC, 'o-', color=c, **MK, label=f'$h = {h}$, bisector strain')
    ax.set_xlim(0.046, -0.106); ax.set_ylim(0, 0.135); ax.set_xlabel('$P$ ($J^2$)'); ax.set_ylabel('optimal strain $\\gamma^*$, $|\\varepsilon^*|$'); ax.legend(loc='upper left', fontsize=6.5); label(ax, 'd', 'spontaneous strain')
    save(fig, 'paper_fig6_ferroelastic_lattice' + SUF)


# ---------------------------------------------------------------- Fig. S1
def figS1():
    fig, axs = plt.subplots(1, 5, figsize=(COL2, 1.9))
    def sk(ax, cA=(0, 0), cC=(0, 0), wA=(1, 1), wC=(1, 1), ang=0):
        ax.add_patch(Ellipse(cA, 2 * wA[0], 2 * wA[1], angle=ang, fc=BLUE, alpha=0.2, ec=BLUE, lw=1.2))
        ax.add_patch(Ellipse(cC, 2 * wC[0], 2 * wC[1], angle=ang, fc=ORANGE, alpha=0.2, ec=ORANGE, lw=1.2, ls='--'))
        ax.plot(*cA, 'o', color=BLUE, ms=2.5); ax.plot(*cC, 'o', color=ORANGE, ms=2.5)
    sk(axs[0]); sk(axs[1], (0.25, 0), (-0.25, 0)); sk(axs[2], wA=(1.2, 0.8), wC=(1.2, 0.8), ang=30); sk(axs[3], wA=(1.15, 1.15), wC=(0.85, 0.85))
    pts = np.array([(i + 0.5 * j, j * np.sqrt(3) / 2) for i in range(-2, 3) for j in range(-1, 2)]) * 0.7; F = np.array([[0.875, 0], [0, 1.125]])
    for p in pts: axs[4].add_patch(Circle(p, 0.07, fc=GREY, ec='none', alpha=0.5)); axs[4].add_patch(Circle(F @ p, 0.11, fc=INK, ec='none'))
    titles = ('symmetric', 'A–C shift, $E_2$ ($\\psi$)', 'ellipse, $E_2$ ($q$)', 'size difference, $B$', 'lattice strain, $E_2$ ($\\varepsilon$)')
    for ax, t, l in zip(axs, titles, 'abcde'): square(ax, 1.7); label(ax, l, t)
    save(fig, 'paper_figS1_modes_schematic')


if __name__ == '__main__' and 'model' in sys.argv:
    pass
elif __name__ == '__main__':
    todo = [a for a in sys.argv[1:] if not a.startswith('--')] or ['1', '2', '3', '4', '5', '6', 'S1']
    for t in todo: globals()['fig' + t]()


def figmodel_preview():
    """Preview for the approval item 'model panel in Fig. 1': three-coupling triangular lattice, sublattices, uud background, mirror line."""
    from dmi_relax import a1, a2
    fig, ax = plt.subplots(figsize=(COL1 * 0.62, 2.0)); pts = {}
    for i in range(-3, 4):
        for j in range(-3, 4):
            p = i * a1 + j * a2
            if np.hypot(*p) < 3.1: pts[(i, j)] = p
    bond = {(0, 1): ('-', 'J_{AB}'), (1, 2): ('--', 'J_{BC}'), (2, 0): (':', 'J_{CA}')}
    for (i, j), p in pts.items():
        for di, dj in ((1, 0), (0, 1), (-1, 1)):
            q = (i + di, j + dj)
            if q not in pts: continue
            s1_, s2_ = (i - j) % 3, (q[0] - q[1]) % 3; key = (s1_, s2_) if (s1_, s2_) in bond else (s2_, s1_)
            ax.plot(*np.array([p, pts[q]]).T, bond[key][0], color=INK2, lw=0.9, zorder=1)
    for (i, j), p in pts.items():
        s_ = (i - j) % 3; col, mk = {0: (BLUE, 'o'), 1: (GREY, 's'), 2: (ORANGE, '^')}[s_]
        ax.plot(*p, mk, color=col, ms=6, mec='white', mew=0.6, zorder=3); ax.annotate('', p + [0, 0.32 * (-1 if s_ == 1 else 1)], p, arrowprops=dict(arrowstyle='->', lw=0.7, color=INK), zorder=4)
    ax.plot([1, 1], [-3, 3], color=MAGENTA, lw=0.8, zorder=0); ax.text(1.08, -2.95, 'mirror through B\\n($J_{AB}=J_{BC}$: A ↔ C)', fontsize=6, color=MAGENTA)
    for k, (ls, t) in enumerate(bond.values()): ax.plot([], [], ls, color=INK2, lw=0.9, label=f'${t}$')
    ax.legend(loc='lower center', ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.2), handlelength=1.5, columnspacing=0.8)
    square(ax, 3.1); label(ax, 'a', 'model: A ○, B □ (hub), C △')
    save(fig, 'preview_fig1_model_panel')


if __name__ == '__main__' and 'model' in sys.argv:
    figmodel_preview()
