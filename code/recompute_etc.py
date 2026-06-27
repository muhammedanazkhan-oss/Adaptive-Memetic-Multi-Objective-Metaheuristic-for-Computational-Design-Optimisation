# -*- coding: utf-8 -*-
import sys, glob, csv, numpy as np
from metrics import norm, spacing
from moh import crowding
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd import GD
from config import ALGOS, SEEDS
_NDS = NonDominatedSorting(); BASE = "/sessions/friendly-festive-planck/mnt/outputs"

def front(op, a, si):
    try: return np.load(BASE + "/results/fronts/etc_%s__%s__%d.npz" % (op, a, si))["F"]
    except Exception: return None

def build_ref(op):
    rng = np.random.default_rng(0); allF = []
    for a in ALGOS:
        for si in range(len(SEEDS)):
            F = front(op, a, si)
            if F is not None and len(F):
                if len(F) > 60:
                    F = F[rng.choice(len(F), 60, replace=False)]
                allF.append(F)
    allF.append(np.load(BASE + "/results/refs/etc_%s_grid.npz" % op)["pf"])
    pool = np.vstack(allF)
    if len(pool) > 8000: pool = pool[rng.choice(len(pool), 8000, replace=False)]
    pool = pool[_NDS.do(pool, only_non_dominated_front=True)]
    if len(pool) > 600:
        pool = pool[np.argsort(-crowding(pool))[:600]]
    zmin = pool.min(0); zmax = pool.max(0); span = np.where(zmax > zmin, zmax - zmin, 1.0)
    np.savez(BASE + "/results/refs/etc_%s.npz" % op, pf=pool, pf_norm=(pool - zmin) / span, zmin=zmin, zmax=zmax)
    print("%s pooled+thinned ref = %d pts" % (op, len(pool)), flush=True)

def recompute():
    rows = list(csv.reader(open(BASE + "/results/runs.csv"))); hdr = rows[0]; body = [r for r in rows[1:] if len(r) > 1]
    keep = [r for r in body if not r[0].startswith("etc")]
    orig = {(r[0], r[1], r[2]): (r[9], r[10]) for r in body if r[0].startswith("etc")}
    new = []
    for op in ["primary", "robust"]:
        d = np.load(BASE + "/results/refs/etc_%s.npz" % op); pfn = d["pf_norm"]; zmin = d["zmin"]; zmax = d["zmax"]; rp = np.full(3, 1.1)
        for a in ALGOS:
            for si in range(len(SEEDS)):
                F = front(op, a, si)
                if F is None or len(F) == 0: continue
                Fn = norm(F, zmin, zmax)
                r = ["etc_%s" % op, a, si, int(SEEDS[si]), float(Hypervolume(ref_point=rp)(Fn)),
                     float(IGD(pfn)(Fn)), float(GD(pfn)(Fn)), spacing(Fn), len(F), "", ""]
                k = (r[0], r[1], str(r[2]))
                if k in orig: r[9], r[10] = orig[k]
                new.append(r)
    w = csv.writer(open(BASE + "/results/runs.csv", "w", newline="")); w.writerow(hdr); w.writerows(keep + new)
    print("recomputed ETC rows:", len(new), flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "primary": build_ref("primary")
    elif cmd == "robust": build_ref("robust")
    elif cmd == "metrics": recompute()
