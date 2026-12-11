"""Compare the direct |eps| = 0.056 bisector energies (skx_bisector_small.csv) with the rigid lattice and with the 16-7 model.
Run from the repository root; prints a table and writes data/skx_bisector_small_summary.csv"""
import numpy as np, pandas as pd
d = pd.read_csv('data/skx_bisector_small.csv'); d['P'] = d.P.round(3)
fine = pd.concat([pd.read_csv('data/skx_shear_fine.csv'), pd.read_csv('data/skx_shear.csv')]); fine['P'] = fine.P.round(3)
s = pd.read_csv('data/skx_shear_fine_summary.csv'); s['P'] = s.P.round(3)
pr = {0.25: pd.read_csv('data/skx_area_pressure.csv'), 0.35: pd.read_csv('data/skx_area_pressure_h035.csv')}
bs = pd.read_csv('data/skx_bisector_stiffness_summary.csv'); bs['P'] = bs.P.round(3)
dl = np.log(11655 / 11664); g1, g2, e = 1 / 9, 2 / 9, 1 / 18; rows = []
for (h, P), g in d.groupby(['h', 'P']):
    q = pr[h]; q = q[q.P.round(3) == P].sort_values('L'); p = np.polyfit(np.log(q.N.values / 2916), q.E_sk.values, 2)[1]; ebg = q.e_bg.values[0]
    ref = fine[(fine.h == h) & (fine.m == 0) & (fine.P == P)].E_per_skyrmion.min() - 2916 * ebg / 9
    E = g.E_sk.min() - ref - p * dl
    ss = s[(s.h == h) & (s.P == P)].iloc[0]; a, C, sig_s = ss.E_aligned_rigid, ss.C, ss.sigma
    b = bs[(bs.h == h) & (bs.P == P)].iloc[0]
    sig, k = np.linalg.solve([[-g1, -g1 ** 3], [-g2, -g2 ** 3]], [b.E_0111 - a - C * g1 ** 2 / 2, b.E_0222 - a - C * g2 ** 2 / 2])
    pred = a - sig * e + C * e ** 2 / 2 - k * e ** 3; simple = a - sig_s * e + C * e ** 2 / 2
    rows.append(dict(h=h, P=P, E_direct=E, E_model=pred, E_simple_shear=simple, a=a, sigma_bis=sig, k=k, shift=g['shift'].mean()))
    print(f'h={h} P={P:+.2f}: E(bisector, |eps|=0.056) direct {E*1e4:+6.2f}e-4 | model (16-7) {pred*1e4:+6.2f} | simple shear at 0.056 {simple*1e4:+6.2f} | a {a*1e4:+5.2f}')
pd.DataFrame(rows).to_csv('data/skx_bisector_small_summary.csv', index=False)
