"""Elastically mediated coupling of the E2 shift between skyrmions (analysis of skx_box6*.csv; no new relaxations).
Each skyrmion i carries the shift s_i at angle a_i. Symmetry (C6v of the lattice, s -> -R s when an operation swaps A and C) allows the
linear coupling  lambda s_i Re[e^{i(a_i + phi0)} eps_i],  eps = (e_xx - e_yy) + 2i e_xy,  with phi0 = 0 or 180 deg only (mirror).
Local strain from skyrmion displacements u_j on the 6 x 6 triangular skyrmion lattice (spacing Lam = 18):
  d_a u_b = (1/3 Lam) sum_j (u_j - u_i)_b e_j,a .
Elastic energy (C/2)|eps_i|^2 + (B/2)(tr e_i)^2. In a box of fixed shape the mean strain is fixed, so only non-uniform arrangements can
relax. For lambda = C = 1:  u_pred = -A^+ f,  relaxation energy R = -(1/2) f.A^+ f / 36 (per skyrmion, times s^2 lambda^2/C).
Tests: (1) the measured centre displacements (skx_box6_centres.csv) against u_pred, scanning phi0; (2) refit the box energies with R added.
Run from scripts/ ; prints the tests and writes data/skx_elastic_mediation.csv"""
import numpy as np, pandas as pd, csv
K, LAM = 6, 18.
a1, a2 = np.array([1., 0.]), np.array([0.5, np.sqrt(3) / 2])
OFF = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


def strain_ops():
    """matrices E (complex traceless, 36 x 72) and T (trace, 36 x 72) acting on u = (ux_0, uy_0, ux_1, ...)"""
    Ec = np.zeros((36, 72), complex); T = np.zeros((36, 72))
    for i in range(K):
        for j in range(K):
            k = i * K + j; G = np.zeros((2, 2, 72))                       # G[a, b] = d_a u_b
            for di, dj in OFF:
                e = di * a1 + dj * a2; m = ((i + di) % K) * K + (j + dj) % K
                for b in range(2):
                    G[:, b, 2 * m + b] += e / (3 * LAM); G[:, b, 2 * k + b] -= e / (3 * LAM)
            exx, eyy, exy = G[0, 0], G[1, 1], 0.5 * (G[0, 1] + G[1, 0])
            Ec[k] = (exx - eyy) + 2j * exy; T[k] = exx + eyy
    return Ec, T


EC, TR = strain_ops()


def relax(ang_deg, s, phi0=0., Bc=1.):
    A = (EC.conj().T @ EC).real + Bc * TR.T @ TR                          # C = 1
    w = s * np.exp(1j * np.radians(np.asarray(ang_deg) + phi0))
    f = (EC.T @ w).real                                                   # d/du of sum Re(w_i eps_i)
    u = -np.linalg.pinv(A, rcond=1e-10) @ f
    return u.reshape(K * K, 2), 0.5 * f @ u / 36


if __name__ == '__main__':
    DD = 'data/' if __import__('os').path.exists('data/skx_box6.csv') else '../data/'
    c = pd.read_csv(DD + 'skx_box6_centres.csv'); out = []
    print('(1) measured centre displacements against the linear-elastic prediction')
    for (seed, P), g in c.groupby(['seed', 'P'], sort=False):
        g = g.sort_values(['i', 'j']); um = g[['ux', 'uy']].values; s = np.hypot(g.sx, g.sy).values; ang = np.degrees(np.arctan2(g.sy, g.sx)).values
        best = None
        for Bc in (0.5, 1., 2., 4., 8., 16., 64.):
            for phi0 in np.arange(0, 360, 15):
                up, _ = relax(ang, s, phi0, Bc); rho = (um * up).sum() / np.sqrt((um ** 2).sum() * (up ** 2).sum())
                if best is None or rho > best[0]: best = (rho, phi0, Bc, (um * up).sum() / (up ** 2).sum())
        rows = [dict(seed=seed, P=P, rms_u=np.sqrt((um ** 2).sum(1).mean()), best_corr=best[0], phi0=best[1], B_over_C=best[2], scale_lambda_over_C=best[3])]
        out += rows; r = rows[0]
        print(f"  {seed:8s} P={P:+.2f}: rms|u| = {r['rms_u']:.3f}, best correlation {r['best_corr']:.3f} at phi0 = {r['phi0']:.0f} deg, B/C = {r['B_over_C']}, lambda/C = {r['scale_lambda_over_C']:+.2f}")
    with open(DD + 'skx_elastic_mediation.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)

    print('\n(2) box energies: nearest-neighbour bond invariants alone vs with the elastic relaxation term')
    d = pd.read_csv(DD + 'skx_box6.csv'); NN = [((1, 0), 0.), ((0, 1), 60.), ((1, -1), -60.)]
    for P, g in d.groupby('P'):
        X = []
        for _, r in g.iterrows():
            a = np.array([float(x) for x in r['angles'].split()]); gr = np.radians(a.reshape(K, K)); f1 = f2 = 0.
            for (di, dj), ph in NN:
                h = np.roll(np.roll(gr, -di, 0), -dj, 1); f1 += np.cos(gr - h).sum() / 36; f2 += np.cos(gr + h - 2 * np.radians(ph)).sum() / 36
            _, R = relax(a, np.full(36, r['shift_abs']), 0., 1.); X.append((f1, f2, R))
        X = np.array(X); E = g.E_per_skyrmion.values; one = np.ones(len(E))
        for name, M in (('F1+F2', np.column_stack([one, X[:, 0], X[:, 1]])), ('F1+F2+R', np.column_stack([one, X[:, 0], X[:, 1], X[:, 2]])),
                        ('R only', np.column_stack([one, X[:, 2]]))):
            cf, *_ = np.linalg.lstsq(M, E, rcond=None); res = (E - M @ cf) * 1e4
            print(f'  P={P:+.2f} {name:8s}: coeffs (1e-4) ' + ', '.join(f'{v*1e4:+.2f}' for v in cf[1:]) + f';  rms resid {np.sqrt((res**2).mean()):.2f}e-4, max {np.abs(res).max():.2f}e-4')
