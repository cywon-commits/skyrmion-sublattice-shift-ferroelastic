"""Companion paper, figures 2 and 4 (d = 0.4, h = 0.25).
Fig. 2: (delta, P) diagram of the isolated skyrmion: continuous onset of the A-C shift (lattice Hessian), first-order segment and strip edge,
        stripe/expansion instability, bulk non-collinear transition.
Fig. 4: (n, phi) continuum theory versus the lattice: onset curve P*(delta), effective quartic b_eff/b_eff(0) along the onset,
        and the induced radius-difference canting phi_1/delta at the onset, for the bare continuum and with the doublet offset dP_hyb.
Inputs: data/generic_onset_summary.csv, generic_followup_stripout.csv, strip_edge_line.csv, generic_followup_line.csv,
        onset_curves_continuum.csv, threshold_shift_check.csv; lattice b_eff and the delta = 0.07 onset from README sections 9-1 and 10.
Run from the repository root; writes figures/paper_fig2_phase_diagram.png and figures/paper_fig4_effective_vs_lattice.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GREY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

# ---------------- Fig. 2 ----------------
on = pd.read_csv('data/generic_onset_summary.csv', skiprows=1); on = on[(on.d == 0.4) & (on.h == 0.25)]
cont = on[on.status == 'onset'][['delta', 'P_star']].values.tolist() + [[0.07, 0.0]]        # delta = 0.07: onset crosses P = 0 (sec. 9-1)
cont = np.array(cont)
Pb = on[['delta', 'P_bulk']].values
st = pd.read_csv('data/generic_followup_stripout.csv'); st = st[st.h == 0.25]
stripe = []
for dl, g in st.groupby('delta'):
    g = g.sort_values('P', ascending=False); k = np.argmax(g.aspect.values > 2)
    stripe.append((dl, 0.5 * (g.P.values[k - 1] + g.P.values[k])))
stripe = np.array(stripe)
# first-order line: delta = 0.075 between 0 and -0.02 (bistable at -0.02), delta = 0.08 at -0.035 (energy crossing, sec. 10), edge 0.08-0.085
fo = np.array([[0.07, 0.0], [0.075, -0.01], [0.08, -0.035]]); fo_err = np.array([[0, 0], [0.01, 0.01], [0.005, 0.005]])
de = 0.0825

fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
ax.fill_between([0, 0.11], -0.1, Pb[:, 1].max(), color='#efefef', zorder=0)
ax.plot(Pb[:, 0], Pb[:, 1], color=GREY, lw=1.5); ax.text(0.003, -0.090, 'non-collinear (bulk transition $P_b$)', color=INK2, fontsize=9)
ax.plot(stripe[:, 0], stripe[:, 1], color=GREY, lw=1.5, ls='--'); ax.text(0.003, -0.064, 'stripe instability', color=INK2, fontsize=9)
ax.plot(cont[:, 0], cont[:, 1], 'o-', color=BLUE, lw=2, ms=6, mec='white', mew=1.5, label='continuous onset (lattice Hessian)', zorder=3)
ax.errorbar(fo[:, 0], fo[:, 1], yerr=fo_err.T, fmt='s', color=ORANGE, ms=6, mec='white', mew=1.5, capsize=3, zorder=3, label='first-order (energy crossing)')
ax.plot(np.r_[fo[:, 0], de, de], np.r_[fo[:, 1], -0.040, -0.072], color=ORANGE, lw=2, zorder=2)
ax.axvspan(de, 0.11, ymin=0, ymax=1, color='white', alpha=0.0)
ax.text(0.012, 0.012, 'symmetric skyrmion\n(A and C cores coincide)', color=INK, fontsize=9)
ax.text(0.012, -0.035, 'shifted skyrmion ($E_2$ order, $\\psi \\neq 0$)', color=INK, fontsize=9)
ax.text(0.0875, -0.03, 'no shift\nbeyond\nstrip edge', color=INK, fontsize=9)
ax.annotate('$\\delta_t \\approx 0.175d$', (0.07, 0.0), (0.045, 0.045), color=INK2, fontsize=9, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.annotate('$\\delta_e \\approx 0.21d$', (de, -0.06), (0.09, -0.052), color=INK2, fontsize=9, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.axhline(0, color=INK2, lw=0.6, ls=':'); ax.text(0.1085, 0.002, '$P = 0$', color=INK2, fontsize=8, ha='right')
ax.set_xlim(0, 0.11); ax.set_ylim(-0.1, 0.06); ax.set_xlabel('$\\delta = (J_{AB}-J_{BC})/(J_{AB}+J_{BC})$'); ax.set_ylabel('$P$')
sec = ax.secondary_xaxis('top', functions=(lambda x: x / 0.4, lambda x: x * 0.4)); sec.set_xlabel('$\\delta/d$')
ax.legend(loc='upper right', fontsize=8.5); ax.set_title('$d = 0.4,\\ h = 0.25$', fontsize=10, loc='left', color=INK2)
fig.savefig('figures/paper_fig2_phase_diagram.png', dpi=200)

# ---------------- Fig. 4 ----------------
cc = pd.read_csv('data/onset_curves_continuum.csv').dropna()
ts = pd.read_csv('data/threshold_shift_check.csv')
lat_b = np.array([[0, 4.2], [0.02, 4.2], [0.04, 4.7], [0.06, 2.8], [0.07, 0.65]]); lat_berr = np.array([0, 0, 0, 0, 0.25])
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7), constrained_layout=True)
lab = {'continuum': ('bare continuum', AQUA, '--'), 'continuum + doublet offset': ('continuum + $\\Delta P_{hyb}$', BLUE, '-')}
for m, g in cc.groupby('model'):
    l, c, ls = lab[m]
    axs[0].plot(g.delta, g.P_star, ls, color=c, lw=2, label=l)
    axs[1].plot(g.delta, g.beff / g.beff.iloc[0], ls, color=c, lw=2, label=l)
axs[0].plot(cont[:, 0], cont[:, 1], 'o', color=INK, ms=6, mec='white', mew=1.5, label='lattice', zorder=3)
axs[0].set_xlabel('$\\delta$'); axs[0].set_ylabel('onset $P^*$'); axs[0].axhline(0, color=INK2, lw=0.6, ls=':'); axs[0].legend(fontsize=8.5)
axs[1].errorbar(lat_b[:, 0], lat_b[:, 1] / 4.2, yerr=lat_berr / 4.2, fmt='o', color=INK, ms=6, mec='white', mew=1.5, capsize=3, label='lattice', zorder=3)
axs[1].axhline(0, color=INK2, lw=0.6, ls=':'); axs[1].set_xlabel('$\\delta$'); axs[1].set_ylabel('$b_{eff}/b_{eff}(0)$ at the onset'); axs[1].legend(fontsize=8.5)
for m, (l, c, ls) in lab.items():
    g = ts[ts.model == m]; axs[2].plot(g.delta, g.phi1_over_delta, ls + 'o', color=c, lw=2, ms=6, mec='white', mew=1.5, label=l)
g = ts[ts.model == 'continuum']; axs[2].plot(g.delta, g.phi1_lattice, 'o', color=INK, ms=6, mec='white', mew=1.5, label='lattice', zorder=3)
axs[2].set_xlabel('$\\delta$'); axs[2].set_ylabel('$\\phi_1^{max}/\\delta$ at the onset'); axs[2].set_ylim(0, 4); axs[2].legend(fontsize=8.5)
for a, t in zip(axs, 'abc'): a.set_title(f'({t})', loc='left', fontsize=10, color=INK)
fig.savefig('figures/paper_fig4_effective_vs_lattice.png', dpi=200)
