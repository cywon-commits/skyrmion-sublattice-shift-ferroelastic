"""Pressure of the 3 x 3 skyrmion lattice, needed to compare the strain-orientation boxes of skx_strain_orientation.py (area -0.31%)
with the hexagonal reference at the nominal spacing 18.
Energies are counted relative to the collinear background: E_sk = (E_total - N e_bg) / 9, so boxes with different site numbers compare.
rot120 states in hexagonal boxes of side 51, 54, 57 (spacing 17, 18, 19; area -10.8%, 0, +11.4%):  p = dE_sk/d(ln A) from the central
difference, curvature from the three points; the correction for the orientation boxes is p * ln(A'/A) with ln(A'/A) = ln(2907/2916).
Run from scripts/ ; writes data/skx_area_pressure.csv"""
import numpy as np, os, csv
from multiprocessing import Pool
from skx_strain_orientation import BoxModel, H, PS
import skx_shear as ss
from skx_lattice import D
os.makedirs('data', exist_ok=True)


def ebg(M):
    S = np.zeros(M.pos.shape[:2] + (3,)); S[..., 2] = np.array([1., -1., 1.])[M.sub]; return M.energy(S) / len(S)


def chain(Lside):
    S = None; out = []
    for P in PS:
        M = BoxModel(((Lside, 0), (0, Lside)), (1., 1., (1 - P) / 2), D, H)
        if S is None: S = ss.build(M, 'rot120')
        S = M.relax(S, sweeps=15000, tol=1e-12); N = len(S)
        out.append(dict(L=Lside, N=N, P=P, E_sk=(M.energy(S) - N * ebg(M)) / 9, e_bg=ebg(M))); print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    with Pool(2) as pool: rows = sum(pool.map(chain, (51, 57, 54), chunksize=1), [])
    with open('data/skx_area_pressure.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
