"""Follow-up to skx_box6.py: do skyrmion centres move off the ideal hexagonal sites, and does that local strain explain why random
director arrangements come within 1e-4 of rot120 at P = -0.04 although the nearest-neighbour bond fit says they should cost ~1e-3?
Hypothesis: the shift psi_i couples linearly to the local shear (lambda Re psi* eps); in a box of fixed shape only the average strain
is fixed, so non-uniform arrangements relax by local displacements u_i of the skyrmions (elastically mediated psi-psi interaction).
Re-runs the rot120, random1 and random2 chains of skx_box6.py (same seeds, same P steps) and records every skyrmion centre and shift.
Run from scripts/ ; writes data/skx_box6_centres.csv (one row per skyrmion per P) and data/skx_box6_states.npz"""
import numpy as np, os, csv, sys, time
from multiprocessing import Pool
import skx_lattice as sl
sl.K = 6
from skx_lattice import RectModel, measure, D
import skx_box6 as b6
os.makedirs('data', exist_ok=True)
L, H, PS = 108, 0.25, (0.02, 0.0, -0.02, -0.04)


def chain(kind):
    S = None; out = []; states = {}
    for P in PS:
        t0 = time.time(); M = RectModel(L, L, (1., 1., (1 - P) / 2), D, H)
        if S is None: S = b6.build(M, kind)
        S = M.relax(S, sweeps=30000, tol=1e-12); sk = measure(M, S); E = M.energy(S) / 36
        ideal = M.centres(); c = np.array([x['centre'] for x in sk]); u = M.minimg(c - ideal); u -= u.mean(0)
        for k, x in enumerate(sk):
            i, j = divmod(k, 6)
            out.append(dict(seed=kind, P=P, i=i, j=j, E_per_skyrmion=E, ux=u[k, 0], uy=u[k, 1], sx=x['shift'][0], sy=x['shift'][1]))
        states[f'{kind}_P{P:+.3f}'] = S.astype(np.float32)
        print(f'{kind} P={P:+.2f}: E/sk={E:.6f} rms|u|={np.sqrt((u**2).sum(1).mean()):.3f}  ({time.time()-t0:.0f} s)', flush=True)
    return out, states


if __name__ == '__main__':
    kinds = sys.argv[1:] or ['rot120', 'random1', 'random2']
    with Pool(2) as pool: res = pool.map(chain, kinds, chunksize=1)
    rows = sum([r[0] for r in res], []); st = {}
    for r in res: st.update(r[1])
    with open('data/skx_box6_centres.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed('data/skx_box6_states.npz', **st)
