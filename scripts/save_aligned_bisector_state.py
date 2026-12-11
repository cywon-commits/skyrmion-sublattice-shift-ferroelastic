"""Save one aligned, bisector-strained 3 x 3 skyrmion-lattice state for figure 6(b): box T1 = 51 a1, T2 = -3 a1 + 57 a2 (|eps| = 0.111),
h = 0.25, P = -0.04, seed ferro180, path P = 0.02 -> -0.04 as in skx_strain_orientation.py.  Run from scripts/ ; writes data/skx_bisector_state.npz"""
import numpy as np, os
import skx_strain_orientation as so
os.makedirs('data', exist_ok=True)
S = None
for P in (0.02, 0.0, -0.02, -0.04):
    M = so.BoxModel(so.BOXES['phase180'] if 'phase180' in so.BOXES else ((51, 0), (-3, 57)), (1., 1., (1 - P) / 2), 0.4, 0.25)
    if S is None: S = so.build(M, 'ferro180')
    S = M.relax(S, sweeps=15000, tol=1e-12)
np.savez_compressed('data/skx_bisector_state.npz', S=S, pos=M.pos, sub=M.sub, B=M.B, T=np.array(M.T), P=-0.04, h=0.25)
