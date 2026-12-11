"""Direct check near the optimal strain: aligned states in a 6 x 6 skyrmion box stretched along the bisector by |eps| = 0.056
(T1 = 105 a1, T2 = -3 a1 + 111 a2; phase 180, area -0.077%), against the extrapolation of README 16-7 (eps* = 0.015-0.08).
Energy per skyrmion relative to the collinear background, corrected with the pressure p of skx_area_pressure.py, compared with the
rigid 3 x 3 reference (16-2) and with E(0.056) predicted from a, C (simple shear) and the bisector sigma, k of 16-7.
Run from scripts/ ; writes data/skx_bisector_small.csv"""
import numpy as np, csv, os
from multiprocessing import Pool
import skx_lattice as sl
import skx_strain_orientation as so
from skx_area_pressure import ebg
RUNS = {0.25: (0.02, 0.0, -0.02), 0.35: (0.02, 0.0, -0.02)}
os.makedirs('data', exist_ok=True)


class Box6(so.BoxModel):
    def __init__(self, *a):
        super().__init__(*a); self.L1 = 108

    def centres(self):
        return np.array([(i + 0.5) / 6 * self.B[0] + (j + 0.5) / 6 * self.B[1] for i in range(6) for j in range(6)])


def build(M, ang):
    a = np.radians(ang); sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,))
    for s, w in ((0, 0.5), (1, 0.0), (2, -0.5)):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for cc in M.centres():
            dp = M.minimg(M.pos - cc - w * np.array([np.cos(a), np.sin(a)])); r = np.hypot(dp[..., 0], dp[..., 1]); mm = r < best; best[mm] = r[mm]; vec[mm] = dp[mm]
        th = 2 * np.arctan2(4.5, best) * np.clip(1.6 - best / 9.0, 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); mm = M.sub == s; S[mm] = (sig * n)[mm]
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def chain(a):
    h, ang = a; sl.K = 6; S = None; out = []
    for P in RUNS[h]:
        M = Box6(((105, 0), (-3, 111)), (1., 1., (1 - P) / 2), sl.D, h)
        if S is None: S = build(M, ang)
        S = M.relax(S, sweeps=30000, tol=1e-12); N = len(S); sk = sl.measure(M, S); sh = np.array([x['shift'] for x in sk]); th = np.arctan2(sh[:, 1], sh[:, 0])
        out.append(dict(h=h, seed=ang, P=P, N=N, E_sk=(M.energy(S) - N * ebg(M)) / 36, align=abs(np.mean(np.exp(1j * th))),
                        angle=np.degrees(np.angle(np.mean(np.exp(1j * th)))), shift=np.linalg.norm(sh, axis=1).mean()))
        print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    with Pool(2) as pool: rows = sum(pool.map(chain, [(h, a) for h in RUNS for a in (180, 0)], chunksize=1), [])
    with open('data/skx_bisector_small.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
