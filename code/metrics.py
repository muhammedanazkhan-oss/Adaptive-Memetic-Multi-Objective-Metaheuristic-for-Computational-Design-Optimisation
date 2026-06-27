# -*- coding: utf-8 -*-
"""Multi-objective quality metrics on a common normalised scale: hypervolume
(HV), inverted generational distance (IGD), generational distance (GD), and
Schott spacing (SP). Normalisation uses each problem's reference-front ideal
and nadir so values are O(1) and comparable across problems."""
import numpy as np
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd import GD


def nd_mask(F):
    F = np.asarray(F, float); n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        d = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        d[i] = False
        keep[d] = False
    return keep


def feasible_nd(F, G=None, tol=1e-6):
    F = np.asarray(F, float)
    if G is not None and len(G) and np.asarray(G).shape[1] > 0:
        cv = np.sum(np.maximum(0.0, np.asarray(G, float)), axis=1)
        feas = cv <= tol
    else:
        feas = np.ones(len(F), bool)
    if feas.sum() == 0:
        return np.empty((0, F.shape[1]))
    Ff = F[feas]
    return Ff[nd_mask(Ff)]


def norm(F, zmin, zmax):
    z = np.asarray(zmax, float) - np.asarray(zmin, float)
    z[z <= 0] = 1.0
    return (np.asarray(F, float) - np.asarray(zmin, float)) / z


def spacing(F):
    F = np.asarray(F, float)
    if len(F) < 2:
        return np.nan
    n = len(F)
    D = np.full(n, np.inf)
    for i in range(n):
        d = np.sum(np.abs(F - F[i]), axis=1)
        d[i] = np.inf
        D[i] = d.min()
    dbar = D.mean()
    return float(np.sqrt(np.sum((D - dbar) ** 2) / (n - 1)))


def all_metrics(F_nd, pf_norm, zmin, zmax, ref=1.1):
    """F_nd: feasible non-dominated objective rows (raw). pf_norm: normalised
    reference front. Returns dict of HV, IGD, GD, SP, n_nd."""
    m = dict(HV=0.0, IGD=np.nan, GD=np.nan, SP=np.nan, n_nd=int(len(F_nd)))
    if len(F_nd) == 0:
        return m
    Fn = norm(F_nd, zmin, zmax)
    nobj = Fn.shape[1]
    rp = np.full(nobj, ref)
    hv = Hypervolume(ref_point=rp)
    m["HV"] = float(hv(Fn))
    if pf_norm is not None and len(pf_norm):
        m["IGD"] = float(IGD(pf_norm)(Fn))
        m["GD"] = float(GD(pf_norm)(Fn))
    m["SP"] = spacing(Fn)
    return m
