"""Final fit in the bisector orientation through eps = 0 (a), 0.056 (6 x 6 box), 0.111 and 0.222 (3 x 3 boxes), all area-corrected:
E(eps) = a - sigma eps + C eps^2 / 2 - k eps^3   (cos 3theta = -1 for the bisector).
Two versions: C fixed to the simple-shear value (the harmonic E2 stiffness of a hexagonal lattice is isotropic) with sigma, k by least
squares; and sigma, C, k free (exact through the three strained points). E* = min over eps > 0.
Run from the repository root; writes data/skx_bisector_final.csv"""
import numpy as np, pandas as pd
sm = pd.read_csv('data/skx_bisector_small_summary.csv'); bs = pd.read_csv('data/skx_bisector_stiffness_summary.csv'); s = pd.read_csv('data/skx_shear_fine_summary.csv')
for t in (sm, bs, s): t['P'] = t.P.round(3)
G = np.array([1 / 18, 1 / 9, 2 / 9]); e = np.linspace(0, 0.3, 30001); rows = []
for _, r in sm.iterrows():
    h, P = r.h, r.P; b = bs[(bs.h == h) & (bs.P == P)].iloc[0]; ss = s[(s.h == h) & (s.P == P)].iloc[0]; a, C0 = ss.E_aligned_rigid, ss.C
    E = np.array([r.E_direct, b.E_0111, b.E_0222])
    (sig1, k1), res, *_ = np.linalg.lstsq(np.stack([-G, -G ** 3], 1), E - a - C0 * G ** 2 / 2, rcond=None)
    rms1 = np.sqrt(np.mean((E - (a - sig1 * G + C0 * G ** 2 / 2 - k1 * G ** 3)) ** 2))
    sig2, C2, k2 = np.linalg.solve(np.stack([-G, G ** 2 / 2, -G ** 3], 1), E - a)
    out = dict(h=h, P=P, a=a, sigma_fixedC=sig1, k_fixedC=k1, rms_fixedC=rms1, sigma_free=sig2, C_free=C2, C_simple=C0, k_free=k2, sigma_simple=ss.sigma, E_star_simple=ss.E_star)
    for tag, sg, C, k in (('fixedC', sig1, C0, k1), ('free', sig2, C2, k2)):
        f = a - sg * e + C * e ** 2 / 2 - k * e ** 3; i = np.argmin(f); out[f'E_star_{tag}'] = f[i]; out[f'eps_{tag}'] = e[i]
    rows.append(out)
    print(f"h={h} P={P:+.2f}: fixed C: sigma {sig1:.4f} k {k1:+.2f} rms {rms1*1e4:.1f}e-4 E* {out['E_star_fixedC']*1e4:+6.2f}e-4 (eps {out['eps_fixedC']:.3f}) | "
          f"free: sigma {sig2:.4f} C {C2:.2f} (simple {C0:.2f}) k {k2:+.2f} E* {out['E_star_free']*1e4:+6.2f} | simple shear E* {ss.E_star*1e4:+6.2f}")
# P without the 6 x 6 point: the same fixed-C model through the two 3 x 3 points (exact)
for _, b in bs.iterrows():
    h, P = b.h, b.P
    if ((sm.h == h) & (sm.P == P)).any(): continue
    ss = s[(s.h == h) & (s.P == P)].iloc[0]; a, C0 = ss.E_aligned_rigid, ss.C; G2 = G[1:]
    sg, k = np.linalg.solve(np.stack([-G2, -G2 ** 3], 1), np.array([b.E_0111, b.E_0222]) - a - C0 * G2 ** 2 / 2)
    f = a - sg * e + C0 * e ** 2 / 2 - k * e ** 3; i = np.argmin(f)
    rows.append(dict(h=h, P=P, a=a, sigma_fixedC=sg, k_fixedC=k, C_simple=C0, sigma_simple=ss.sigma, E_star_simple=ss.E_star, E_star_fixedC=f[i], eps_fixedC=e[i]))
    print(f"h={h} P={P:+.2f} (two points): sigma {sg:.4f} k {k:+.2f} E* {f[i]*1e4:+7.2f}e-4 (eps {e[i]:.3f})")
pd.DataFrame(rows).sort_values(['h', 'P'], ascending=[True, False]).to_csv('data/skx_bisector_final.csv', index=False)
