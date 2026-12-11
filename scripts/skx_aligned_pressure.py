"""Pressure of the aligned (ferro) skyrmion lattice, to correct the area -0.31% bisector boxes with the pressure of the state actually in them
(skx_area_pressure.py used rot120).  Seed ferro180 (shift along a bond), hexagonal boxes of side 51, 54, 57, h = 0.25 and 0.35.
Run from scripts/ ; writes data/skx_aligned_pressure.csv"""
import numpy as np, csv, os
from multiprocessing import Pool
from skx_strain_orientation import BoxModel, build
from skx_lattice import measure, D
from skx_area_pressure import ebg
RUNS = {0.25: (0.02, 0.0, -0.02, -0.04, -0.08), 0.35: (0.02, 0.0, -0.02, -0.04, -0.06)}
os.makedirs('data', exist_ok=True)


def chain(a):
    h, Lside = a; S = None; out = []
    for P in RUNS[h]:
        M = BoxModel(((Lside, 0), (0, Lside)), (1., 1., (1 - P) / 2), D, h)
        if S is None: S = build(M, 'ferro180')
        S = M.relax(S, sweeps=15000, tol=1e-12); N = len(S); sk = measure(M, S); sh = np.array([x['shift'] for x in sk])
        ang = np.arctan2(sh[:, 1], sh[:, 0])
        out.append(dict(h=h, L=Lside, N=N, P=P, E_sk=(M.energy(S) - N * ebg(M)) / 9, e_bg=ebg(M), align=abs(np.mean(np.exp(1j * ang))), shift=np.linalg.norm(sh, axis=1).mean()))
        print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    with Pool(2) as pool: rows = sum(pool.map(chain, [(h, L) for h in RUNS for L in (51, 57, 54)], chunksize=1), [])
    with open('data/skx_aligned_pressure.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
