# -*- coding: utf-8 -*-
"""Build continuous ROM reference Pareto fronts for the ETC problem (high-budget
NSGA-III on the ROM, pooled with the exact grid points). Keep the grid front as
a discrete cross-check."""
import numpy as np, shutil, os
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from rom_problem import ETCProblemROM
from metrics import nd_mask
import problems as PB
BASE = PB.BASE
for op in ["primary", "robust"]:
    nm = "etc_" + op
    # backup existing grid ref
    src = BASE + "/results/refs/%s.npz" % nm
    if not os.path.exists(BASE + "/results/refs/%s_grid.npz" % nm):
        shutil.copy(src, BASE + "/results/refs/%s_grid.npz" % nm)
    grid = np.load(BASE + "/results/refs/%s_grid.npz" % nm)["pf"]
    p = ETCProblemROM(op=op)
    rd = get_reference_directions("das-dennis", 3, n_partitions=18)  # 190
    Fs = [grid]
    for seed in [1, 2, 3]:
        res = minimize(p, NSGA3(ref_dirs=rd), ("n_gen", 350), seed=seed, verbose=False)
        if res.F is not None:
            Fs.append(np.atleast_2d(res.F))
    F = np.vstack(Fs); F = F[nd_mask(F)]
    zmin = F.min(0); zmax = F.max(0); span = np.where(zmax > zmin, zmax - zmin, 1.0)
    np.savez(src, pf=F, pf_norm=(F - zmin) / span, zmin=zmin, zmax=zmax)
    print("%s: continuous ref = %d points; eta[%.3f,%.3f] Wp[%.4f,%.3f] Nu[%.1f,%.1f]" %
          (nm, len(F), -F[:,0].max(), -F[:,0].min(), F[:,1].min(), F[:,1].max(), -F[:,2].max(), -F[:,2].min()))
print("DONE")
