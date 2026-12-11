"""Analytic form of the strip edge (section VI of the companion paper): saturation of the induced A-C radius difference.
Zero-dimensional reduction of sections 13-15:
  induced radius difference phi1:   3 (P - P_m0) phi1 + beta u phi1^3 = sigma delta          (m = 0, saturating)
  doublet threshold:                3 (P - P_s0) + 3 alpha u phi1^2 = 0                      (mass 3u phi1^2 added by the quartic term)
Put y = P_s0 - P >= 0 (how far the threshold is pushed down) and Delta = P_s0 - P_m0 > 0. On the threshold u phi1^2 = y/alpha, so
  delta(y) = [3 Delta - k y] sqrt(y) / N,     k = 3 - beta/alpha,  N = sigma sqrt(alpha u).
If k > 0 the threshold line has a FOLD at y* = Delta/k:  delta_e = 2 Delta^(3/2) / (N sqrt k),  and with t = y/y*
  delta/delta_e = sqrt(t) (3 - t) / 2,     P = P_s0 - (Delta/k) t          (universal shape; small delta: P_s0 - P = (N delta/3 Delta)^2).
Without saturation (beta = 0, phi1 = sigma delta / 3(P - P_m0)) k = 3 and the fold comes early, at y* = Delta/3 with delta_e smaller by
sqrt(k_fit/3); the saturation pushes the fold down to y* = Delta/k with k ~ 1.
Fits k and N to the continuum thresholds of radial_effective.csv (b = h/d^2 = 1.56: P_s0 = 0.176 d^2, P_m0 = -0.077 d^2, section 15)
and checks the fold against the continuum strip end (half-width 0.15 d, b_eff -> 0 at 0.155 d).
Run from scripts/ ; prints the fit."""
import numpy as np, pandas as pd
from scipy.optimize import least_squares
DD = 'data/' if __import__('os').path.exists('data/radial_effective.csv') else '../data/'
r = pd.read_csv(DD + 'radial_effective.csv')
g = r[(r.h / r.d ** 2).round(2) == 1.56]
x = g.delta_over_d.values; y = (1 - g.P_over_P0.values) * 0.176          # y in units of d^2
m = x > 0; x, y = x[m], y[m]; Delta = 0.176 + 0.077
res = least_squares(lambda p: (3 * Delta - p[0] * y) * np.sqrt(y) / p[1] - x, [1.0, 1.0])
k, N = res.x; ys = Delta / k; de = 2 * Delta ** 1.5 / (N * np.sqrt(k))
print(f'b = 1.56, {len(x)} thresholds (d = 0.2-0.5): k = {k:.3f}, N = {N:.3f} (d units), rms misfit in delta/d = {np.sqrt((res.fun**2).mean()):.4f}')
print(f'  fold: delta_e = {de:.4f} d at P = P_s0 - Delta/k = {0.176 - ys:+.4f} d^2  (continuum strip half-width 0.15 d, b_eff = 0 at 0.155 d)')
for xi, yi in sorted(set(zip(np.round(x, 3), np.round(y, 4)))):
    t = yi / ys; print(f'  delta/d = {xi:.3f}: t = {t:.3f}, model delta/d = {de * np.sqrt(t) * (3 - t) / 2:.4f}')
print(f'  implied beta/alpha = 3 - k = {3 - k:.2f};  without saturation (k = 3, same N): delta_e = {2 * Delta ** 1.5 / (N * np.sqrt(3)):.4f} d at P = {0.176 - Delta / 3:+.4f} d^2')
print('\nlattice, d = 0.4, h = 0.25 (P_s0 = 0.033, P_m0 = -0.0126; thresholds from threshold_shift_check / section 13):')
yl = np.array([0.0013, 0.0063, 0.0178]); dl = np.array([0.02, 0.04, 0.06]); Dl = 0.033 + 0.0126
res = least_squares(lambda p: (3 * Dl - p[0] * yl) * np.sqrt(yl) / p[1] - dl, [1.0, 1.0]); kl, Nl = res.x
print(f'  k = {kl:.2f}, fold delta_e = {2 * Dl ** 1.5 / (Nl * np.sqrt(kl)):.3f} at P = {0.033 - Dl / kl:+.4f};  misfit {np.abs(res.fun).max():.4f}'
      '  (lattice: continuous threshold reaches P = 0 at delta = 0.07, bistable 0.075-0.08, no shifted state beyond 0.085)')
