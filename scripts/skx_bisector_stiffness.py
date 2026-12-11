"""Second strain point in the bisector orientation, to measure its own stiffness C (README 16-5 used the simple-shear C).
Box T1 = 51 a1 - 6 a2, T2 = 57 a2: |eps| = 0.222, phase 180 (stretch along the bisector), area -0.31% as the |eps| = 0.111 box, so the
pressure correction is the same.  With a (aligned, unstrained; skx_shear_fine_summary.csv), E(0.111) and E(0.222):
E(eps) = a - sigma |eps| + C |eps|^2 / 2  ->  sigma, C, E* = a - sigma^2 / 2C, eps* = sigma / C.
Run from scripts/ ; writes data/skx_bisector_stiffness.csv"""
import csv, os
from multiprocessing import Pool
import skx_strain_orientation as so
so.BOXES['bisector2'] = ((51, -6), (0, 57))
SEEDS = [f'ferro{a}' for a in (0, 60, 120, 180, 240, 300)]
RUNS = {0.25: (0.02, 0.0, -0.02, -0.04, -0.08), 0.35: (0.02, 0.0, -0.02, -0.04, -0.06)}
os.makedirs('data', exist_ok=True)


def job(a):
    h, k = a; so.H = h; so.PS = RUNS[h]; out = so.chain(('bisector2', k))
    for r in out: r['h'] = h
    return out


if __name__ == '__main__':
    with Pool(2) as pool: rows = sum(pool.map(job, [(h, k) for h in RUNS for k in SEEDS], chunksize=1), [])
    with open('data/skx_bisector_stiffness.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
