"""h = 0.35 version of the strain-orientation check (bisector box only, where the gain is largest at h = 0.25) and of the pressure fit.
Run from scripts/ ; writes data/skx_strain_orientation_phase180_h035.csv and data/skx_area_pressure_h035.csv"""
import csv, os
from multiprocessing import Pool
import skx_strain_orientation as so, skx_area_pressure as ap
so.H = 0.35; so.PS = (0.02, 0.0, -0.02, -0.04, -0.06); ap.H = 0.35; ap.PS = so.PS
os.makedirs('data', exist_ok=True)


def job(a):
    return so.chain(a) if a[0] == 'phase180' else ap.chain(a[1])


if __name__ == '__main__':
    jobs = [('phase180', k) for k in so.SEEDS] + [('hex', 51), ('hex', 57), ('hex', 54)]
    with Pool(2) as pool: res = pool.map(job, jobs, chunksize=1)
    for name, part in (('skx_strain_orientation_phase180_h035', res[:-3]), ('skx_area_pressure_h035', res[-3:])):
        rows = sum(part, [])
        with open(f'data/{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
