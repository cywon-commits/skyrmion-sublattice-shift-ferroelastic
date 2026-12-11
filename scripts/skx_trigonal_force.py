"""Why rot120 skyrmion centres move in a sqrt3 x sqrt3 (K-point) pattern that a continuum strain model cannot produce (README 16-4, [미해결]).
Symmetry: with complex shift s_j and bond angle phi, the A<->C swap (60-degree rotation on the mirror line) sends s -> exp(i 240) s, a bond
exp(i phi) -> exp(i 60) exp(i phi), and a force f -> exp(i 60) f.  The nearest-neighbour forces linear in a neighbour's shift allowed by C6v are
   f_i = k1 sum_j s_j* exp(-i phi_ij)   (first harmonic: the long-wavelength term, lambda Re(psi* eps) in the continuum)
       + k3 sum_j s_j  exp(-3i phi_ij)  (third harmonic: lattice-scale, vanishes as q^3 at long wavelength)
with real k1, k3 (mirror).  For a uniform shift both sums vanish; for rot120 the first vanishes and the second is 3(s_B - s_C), perpendicular to s_A.
Fit u_i = c1 F1_i + c3 F3_i to the centre displacements of data/skx_box6_centres.csv (rot120, random1, random2; 6 x 6 box of fixed shape).
Run from the repository root; writes data/skx_trigonal_force.csv"""
import numpy as np, pandas as pd, csv
d = pd.read_csv('data/skx_box6_centres.csv')
NBR = [((1, 0), 0), ((-1, 0), 180), ((0, 1), 60), ((0, -1), 240), ((-1, 1), 120), ((1, -1), 300)]
rows = []
for P, g in d.groupby('P'):
    U, F1, F3, lab = [], [], [], []
    for seed, h in g.groupby('seed'):
        u = np.zeros((6, 6), complex); s = np.zeros((6, 6), complex)
        for _, r in h.iterrows(): u[r.i, r.j] = r.ux + 1j * r.uy; s[r.i, r.j] = r.sx + 1j * r.sy
        f1 = np.zeros_like(s); f3 = np.zeros_like(s)
        for (di, dj), ang in NBR:
            sj = np.roll(s, (-di, -dj), (0, 1)); e = np.exp(1j * np.radians(ang)); f1 += np.conj(sj) / e; f3 += sj / e ** 3
        U.append(u.ravel()); F1.append(f1.ravel()); F3.append(f3.ravel()); lab += [seed] * 36
    U, F1, F3 = map(np.concatenate, (U, F1, F3)); lab = np.array(lab)
    X = np.stack([F1, F3], 1); c, *_ = np.linalg.lstsq(X, U, rcond=None); res = U - X @ c
    r2 = 1 - np.vdot(res, res).real / np.vdot(U, U).real
    out = dict(P=P, c1=c[0].real, c1_imag=c[0].imag, c3=c[1].real, c3_imag=c[1].imag, R2_both=r2)
    for seed in ('rot120', 'random1', 'random2'):
        m = lab == seed; cc = np.vdot(F3[m], U[m]) / np.vdot(F3[m], F3[m]); out[f'c3_{seed}'] = cc.real; out[f'c3_{seed}_arg'] = np.degrees(np.angle(cc))
        if seed == 'rot120': rr = U[m] - cc * F3[m]; out['R2_rot120_F3'] = 1 - np.vdot(rr, rr).real / np.vdot(U[m], U[m]).real
    rows.append(out); print({k: round(v, 4) for k, v in out.items()})
with open('data/skx_trigonal_force.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
