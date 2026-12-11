"""Fit E(eps) = a - sigma|eps| + C|eps|^2/2 in the bisector orientation through eps = 0 (a, from the aligned unstrained state of
skx_shear_fine_summary.csv), 0.111 and 0.222 (both boxes area -0.31%, background-subtracted, corrected with the rot120 pressure).
Run from the repository root; writes data/skx_bisector_stiffness_summary.csv"""
import numpy as np, pandas as pd
rows = []
fine = pd.concat([pd.read_csv('data/skx_shear_fine.csv'), pd.read_csv('data/skx_shear.csv')]); fine['P'] = fine.P.round(3)
s = pd.read_csv('data/skx_shear_fine_summary.csv'); s['P'] = s.P.round(3)
b2 = pd.read_csv('data/skx_bisector_stiffness.csv'); b2['P'] = b2.P.round(3)
one = {0.25: pd.read_csv('data/skx_strain_orientation_phase180.csv'), 0.35: pd.read_csv('data/skx_strain_orientation_phase180_h035.csv')}
pr = {0.25: pd.read_csv('data/skx_area_pressure.csv'), 0.35: pd.read_csv('data/skx_area_pressure_h035.csv')}
dl = np.log(2907 / 2916)
for h in (0.25, 0.35):
    o = one[h]; o['P'] = o.P.round(3); q = pr[h]; q['P'] = q.P.round(3)
    for P in sorted(b2[b2.h == h].P.unique(), reverse=True):
        qq = q[q.P == P].sort_values('L'); p = np.polyfit(np.log(qq.N.values / 2916), qq.E_sk.values, 2)[1]; ebg = qq.e_bg.values[0]
        ref = fine[(fine.h == h) & (fine.m == 0) & (fine.P == P)].E_per_skyrmion.min() - 2916 * ebg / 9
        E1 = o[o.P == P].E_per_skyrmion.min() - 2907 * ebg / 9 - ref - p * dl
        E2 = b2[(b2.h == h) & (b2.P == P)].E_per_skyrmion.min() - 2907 * ebg / 9 - ref - p * dl
        r = s[(s.h == h) & (s.P == P)].iloc[0]; a = r.E_aligned_rigid; g = np.array([0, 1 / 9, 2 / 9]); E = np.array([a, E1, E2])
        c2, c1, c0 = np.polyfit(g, E, 2); sig, C = -c1, 2 * c2
        Es, es = (a - sig ** 2 / (2 * C), sig / C) if sig > 0 and C > 0 else (min(E), np.nan)
        rows.append(dict(h=h, P=P, a=a, E_0111=E1, E_0222=E2, sigma=sig, C=C, C_simple=r.C, eps_opt=es, E_star=Es, E_star_simple=r.E_star))
        print({k: round(v, 5) for k, v in rows[-1].items()})
pd.DataFrame(rows).to_csv('data/skx_bisector_stiffness_summary.csv', index=False)
