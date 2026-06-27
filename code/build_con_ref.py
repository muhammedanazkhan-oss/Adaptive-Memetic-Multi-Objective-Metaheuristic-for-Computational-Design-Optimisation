# -*- coding: utf-8 -*-
"""Build pooled all-seed reference fronts for CONSTR, TNK, OSY = ND(high-budget
union all algorithm-seed fronts), then recompute their HV/IGD/GD/spacing for
every run against the pooled reference and update runs.csv."""
import sys, glob, csv, os, shutil, numpy as np
from metrics import norm, spacing
from moh import crowding
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd import GD
from config import ALGOS, SEEDS
import problems as PB
_NDS = NonDominatedSorting(); BASE = "/sessions/friendly-festive-planck/mnt/outputs"
FR = BASE + "/results/fronts_con"; PROBS = ["constr", "tnk", "osy"]

def build():
    for pr in PROBS:
        # backup old reference
        src = BASE + "/results/refs/%s.npz" % pr
        if not os.path.exists(BASE + "/results/refs/%s_highbudget.npz" % pr):
            shutil.copy(src, BASE + "/results/refs/%s_highbudget.npz" % pr)
        hb = np.load(BASE + "/results/refs/%s_highbudget.npz" % pr)["pf"]
        allF = [hb]
        for f in glob.glob(FR + "/%s__*.npz" % pr):
            allF.append(np.load(f)["F"])
        pool = np.vstack(allF)
        rng = np.random.default_rng(0)
        if len(pool) > 9000:
            pool = pool[rng.choice(len(pool), 9000, replace=False)]
        pool = pool[_NDS.do(pool, only_non_dominated_front=True)]
        if len(pool) > 600:
            pool = pool[np.argsort(-crowding(pool))[:600]]
        zmin = pool.min(0); zmax = pool.max(0); span = np.where(zmax > zmin, zmax - zmin, 1.0)
        np.savez(src, pf=pool, pf_norm=(pool - zmin) / span, zmin=zmin, zmax=zmax)
        print("%s pooled ref = %d pts" % (pr, len(pool)), flush=True)

def recompute():
    rows = list(csv.reader(open(BASE + "/results/runs.csv"))); hdr = rows[0]; body = [r for r in rows[1:] if len(r) > 1]
    keep = [r for r in body if r[0] not in PROBS]
    orig = {(r[0], r[1], r[2]): (r[9], r[10]) for r in body if r[0] in PROBS}
    new = []
    for pr in PROBS:
        d = np.load(BASE + "/results/refs/%s.npz" % pr); pfn = d["pf_norm"]; zmin = d["zmin"]; zmax = d["zmax"]; rp = np.full(pfn.shape[1], 1.1)
        for a in ALGOS:
            for si in range(len(SEEDS)):
                fp = FR + "/%s__%s__%d.npz" % (pr, a, si)
                if not os.path.exists(fp): continue
                F = np.load(fp)["F"]
                if F is None or len(F) == 0: continue
                Fn = norm(F, zmin, zmax)
                r = [pr, a, si, int(SEEDS[si]), float(Hypervolume(ref_point=rp)(Fn)),
                     float(IGD(pfn)(Fn)), float(GD(pfn)(Fn)), spacing(Fn), len(F), "", ""]
                k = (pr, a, str(si))
                if k in orig: r[9], r[10] = orig[k]
                new.append(r)
    w = csv.writer(open(BASE + "/results/runs.csv", "w", newline="")); w.writerow(hdr); w.writerows(keep + new)
    print("recomputed constrained rows:", len(new), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "build": build()
    else: recompute()
