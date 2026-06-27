# -*- coding: utf-8 -*-
"""Build a reference Pareto front and normalisation (ideal/nadir) for every
problem. ZDT/DTLZ use analytical fronts; ETC uses the exact 1,512-grid front;
constrained problems use a high-budget NSGA-II reference run (seed 1)."""
import os, sys, json, numpy as np
import problems as PB
from metrics import nd_mask
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2

OUT = PB.BASE + "/results/refs"
os.makedirs(OUT, exist_ok=True)


def reference_front(name):
    pf = PB.true_pf(name)
    if pf is not None:
        return pf
    p = PB.make_problem(name)
    res = minimize(p, NSGA2(pop_size=120), ("n_gen", 700), seed=1, verbose=False)
    F = res.F
    return F[nd_mask(F)]


def main():
    todo = PB.BENCH_ALL + ["etc_primary", "etc_robust"]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        todo = [only]
    summ = {}
    spath = PB.BASE + "/results/norm_summary.json"
    if os.path.exists(spath):
        summ = json.load(open(spath))
    for nm in todo:
        fp = OUT + "/" + nm + ".npz"
        if os.path.exists(fp) and only is None:
            summ[nm] = summ.get(nm, {})
            continue
        pf = reference_front(nm)
        zmin = pf.min(0); zmax = pf.max(0)
        z = zmax - zmin; z[z <= 0] = 1.0
        pf_norm = (pf - zmin) / z
        np.savez(fp, pf=pf, pf_norm=pf_norm, zmin=zmin, zmax=zmax)
        summ[nm] = dict(n_ref=int(len(pf)), zmin=zmin.tolist(), zmax=zmax.tolist())
        print("%-12s ref=%4d zmin=%s zmax=%s" % (nm, len(pf), np.round(zmin, 3), np.round(zmax, 3)), flush=True)
    json.dump(summ, open(spath, "w"), indent=2)
    done = [nm for nm in PB.BENCH_ALL + ["etc_primary", "etc_robust"]
            if os.path.exists(OUT + "/" + nm + ".npz")]
    print("REFS DONE %d/%d" % (len(done), len(PB.BENCH_ALL) + 2), flush=True)


if __name__ == "__main__":
    main()
