"""Does the ferroelastic gain depend on the orientation of the E2 strain relative to the crystal?
Sections 16-1/16-2 used simple shear only: box T1 = 54 a1, T2 = 54 a2 + m a1, an E2 strain of size |eps| = gamma and phase 30 + 60k degrees
(eps = (e_xx - e_yy) + 2i e_xy).  With 3 x 3 skyrmions and all box entries multiples of 3, the other symmetry-distinct orientation (phase 60k)
is reachable at |eps| = 0.111 with area change -0.3%:  T1 = 57 a1, T2 = 3 a1 + 51 a2  (phase 0).
Symmetry: the hexagonal lattice's elastic energy is isotropic to second order, and the linear coupling lambda Re(psi* eps) has no preferred
phase in the continuum; a dependence on orientation comes only from lattice anisotropy (sixth harmonic) and from pinning of the director.
Test: aligned states (ferro seeds) in the phase-0 box versus the simple-shear fit E_al(gamma) = a - sigma |gamma| + C gamma^2 / 2 at |eps| = 0.111.
phase 0 stretches along a bond direction, phase 180 along the bisector; both boxes have the same area (-0.3%), so their difference is free of
the skyrmion-lattice pressure and of the site count. `python3 skx_strain_orientation.py phase180` adds the second box.
Run from scripts/ ; writes data/skx_strain_orientation.csv (data/skx_strain_orientation_phase180.csv for the second box)"""
import numpy as np, os, csv
from multiprocessing import Pool
from dmi_relax import a1, a2, NB, Model
import skx_lattice as sl
sl.K = 3
from skx_lattice import measure, D
import skx_shear as ss
os.makedirs('data', exist_ok=True)
H, PS = 0.25, (0.02, 0.0, -0.02, -0.04, -0.08)
BOXES = {'phase0': ((57, 0), (3, 51)), 'phase180': ((51, 0), (-3, 57)), 'simple_m0': ((54, 0), (0, 54))}
SEEDS = [f'ferro{a}' for a in (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330)]


class BoxModel(Model):
    """Triangular lattice in a general periodic supercell T (rows: supercell vectors in units of a1, a2). Sites flattened to shape (N, 1)."""
    def __init__(self, T, J, d, h):
        T = np.array(T); self.T, self.J, self.d, self.h = T, J, d, h; self.L1 = 54
        self.B = T @ np.array([a1, a2]); N = abs(int(round(np.linalg.det(T))))
        Tinv = np.linalg.inv(T.astype(float)); idx = {}; pts = []
        lo = T.min(0).min() - 1; hi = T.max(0).max() + abs(T).sum() + 1
        for i in range(-abs(T).sum(), abs(T).sum() + 1):
            for j in range(-abs(T).sum(), abs(T).sum() + 1):
                f = np.array([i, j]) @ Tinv
                if np.all(f >= -1e-9) and np.all(f < 1 - 1e-9): idx[(i, j)] = len(pts); pts.append((i, j))
        assert len(pts) == N, (len(pts), N)
        P = np.array(pts); self.ij = P
        self.sub = ((P[:, 0] - P[:, 1]) % 3)[:, None]; self.pos = (P[:, 0:1, None] * a1 + P[:, 1:2, None] * a2)
        def wrap(i, j):
            f = np.array([i, j]) @ Tinv; n = np.floor(f + 1e-9); q = np.array([i, j]) - n @ T; return idx[(int(round(q[0])), int(round(q[1])))]
        Jm = np.zeros((3, 3)); Jm[0, 1] = Jm[1, 0] = J[0]; Jm[1, 2] = Jm[2, 1] = J[1]; Jm[2, 0] = Jm[0, 2] = J[2]
        self.nbr, self.Jn, self.Dn = [], [], []
        for di, dj in NB:
            self.nbr.append(np.array([wrap(i + di, j + dj) for i, j in pts]))
            dl = di * a1 + dj * a2; dl = dl / np.linalg.norm(dl); Jb = Jm[self.sub, (self.sub + di - dj) % 3]
            self.Jn.append(Jb[..., None]); self.Dn.append(d * Jb[..., None] * np.array([-dl[1], dl[0], 0.]))

    def grad(self, S):
        g = np.zeros_like(S)
        for nb, Jb, Db in zip(self.nbr, self.Jn, self.Dn):
            Sn = S[nb]; g += Jb * Sn + np.cross(Sn, Db)
        g[..., 2] -= self.h; return g

    def centres(self):
        return np.array([(i + 0.5) / 3 * self.B[0] + (j + 0.5) / 3 * self.B[1] for i in range(3) for j in range(3)])

    def minimg(self, dp):
        fr = dp @ np.linalg.inv(self.B); fr -= np.round(fr); return fr @ self.B


def build(M, kind):
    a = np.radians(float(kind[5:])); sig = np.array([1., -1., 1.])[M.sub][..., None]; S = np.zeros(M.pos.shape[:2] + (3,))
    for s, w in ((0, 0.5), (1, 0.0), (2, -0.5)):
        best = np.full(M.pos.shape[:2], 1e9); vec = np.zeros(M.pos.shape)
        for cc in M.centres():
            dp = M.minimg(M.pos - cc - w * np.array([np.cos(a), np.sin(a)])); r = np.hypot(dp[..., 0], dp[..., 1]); mm = r < best; best[mm] = r[mm]; vec[mm] = dp[mm]
        th = 2 * np.arctan2(4.5, best) * np.clip(1.6 - best / 9.0, 0, 1); ph = np.arctan2(vec[..., 1], vec[..., 0]) + np.pi
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); mm = M.sub == s; S[mm] = (sig * n)[mm]
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def chain(args):
    box, kind = args; S = None; out = []
    for P in PS:
        M = BoxModel(BOXES[box], (1., 1., (1 - P) / 2), D, H)
        if S is None: S = build(M, kind)
        S = M.relax(S, sweeps=15000, tol=1e-12); sk = measure(M, S); sh = np.array([x['shift'] for x in sk]); ang = np.degrees(np.arctan2(sh[:, 1], sh[:, 0]))
        out.append(dict(box=box, seed=kind, P=P, E_per_skyrmion=M.energy(S) / 9, shift_abs=np.linalg.norm(sh, axis=1).mean(),
                        net_alignment=np.abs(np.mean(np.exp(1j * np.radians(ang)))), mean_angle=np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ang)))))))
        print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    import sys
    second = sys.argv[1:] == ['phase180']
    jobs = [('phase180', k) for k in SEEDS] if second else [('phase0', k) for k in SEEDS] + [('simple_m0', 'ferro0')]
    with Pool(2) as pool: rows = sum(pool.map(chain, jobs, chunksize=1), [])
    with open('data/skx_strain_orientation' + ('_phase180' if second else '') + '.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
