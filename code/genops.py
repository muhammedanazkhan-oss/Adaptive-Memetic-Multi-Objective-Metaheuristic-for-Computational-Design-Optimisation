# -*- coding: utf-8 -*-
"""Vectorised genetic operators (SBX, polynomial mutation, DE) and a compact
NSGA-III reference-point survival used by the proposed hybrid."""
import numpy as np
from moh import constrained_fronts, crowding


def sbx(P1, P2, xl, xu, rng, eta=20.0, pc=0.9):
    n, d = P1.shape
    c1, c2 = P1.copy(), P2.copy()
    cross = (rng.random((n, d)) <= 0.5) & (np.abs(P1 - P2) > 1e-14) & (rng.random((n, 1)) <= pc)
    x1 = np.minimum(P1, P2); x2 = np.maximum(P1, P2)
    dx = np.where(x2 > x1, x2 - x1, 1e-14)
    u = rng.random((n, d))
    XL = np.broadcast_to(xl, (n, d)); XU = np.broadcast_to(xu, (n, d))
    beta1 = 1 + 2 * (x1 - XL) / dx; beta2 = 1 + 2 * (XU - x2) / dx
    a1 = 2 - beta1 ** (-(eta + 1)); a2 = 2 - beta2 ** (-(eta + 1))
    bq1 = np.where(u <= 1 / a1, (u * a1) ** (1 / (eta + 1)), (1 / (2 - u * a1)) ** (1 / (eta + 1)))
    bq2 = np.where(u <= 1 / a2, (u * a2) ** (1 / (eta + 1)), (1 / (2 - u * a2)) ** (1 / (eta + 1)))
    o1 = 0.5 * ((x1 + x2) - bq1 * dx); o2 = 0.5 * ((x1 + x2) + bq2 * dx)
    c1 = np.where(cross, o1, c1); c2 = np.where(cross, o2, c2)
    return np.clip(c1, xl, xu), np.clip(c2, xl, xu)


def poly_mut(C, xl, xu, rng, eta=20.0, pm=None):
    n, d = C.shape
    pm = 1.0 / d if pm is None else pm
    do = rng.random((n, d)) < pm
    u = rng.random((n, d))
    XL = np.broadcast_to(xl, (n, d)); XU = np.broadcast_to(xu, (n, d))
    dxr = np.where(XU > XL, XU - XL, 1.0)
    d1 = (C - XL) / dxr; d2 = (XU - C) / dxr
    v1 = 2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)
    v2 = 2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)
    dq = np.where(u <= 0.5, v1 ** (1 / (eta + 1)) - 1, 1 - v2 ** (1 / (eta + 1)))
    C2 = C + np.where(do, dq * dxr, 0.0)
    return np.clip(C2, xl, xu)


def genetic_offspring(P, xl, xu, rng):
    n = len(P)
    a = rng.permutation(n); b = rng.permutation(n)
    c1, c2 = sbx(P[a], P[b], xl, xu, rng)
    off = np.vstack([c1, c2])[:n]
    return poly_mut(off, xl, xu, rng)


def de_offspring(P, xl, xu, rng, F=0.5, CR=0.9):
    n, d = P.shape
    off = P.copy()
    for i in range(n):
        r = rng.choice(n, 3, replace=False)
        v = P[r[0]] + F * (P[r[1]] - P[r[2]])
        j = rng.integers(d)
        m = rng.random(d) < CR; m[j] = True
        off[i] = np.where(m, v, P[i])
    return np.clip(off, xl, xu)


def assoc(Fn, rd):
    rdn = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    proj = Fn @ rdn.T
    perp = np.sqrt(np.maximum(0.0, (Fn ** 2).sum(1, keepdims=True) - proj ** 2))
    a = np.argmin(perp, axis=1)
    dmin = perp[np.arange(len(Fn)), a]
    return a, dmin


def refpoint_survival(X, F, CV, rd, n):
    """NSGA-III environmental selection (feasibility-first, reference-point
    niching on the splitting front)."""
    fronts = constrained_fronts(F, CV)
    sel = []
    last = None
    for fr in fronts:
        fr = list(np.asarray(fr, int))
        if len(sel) + len(fr) < n:
            sel.extend(fr)
        else:
            last = fr
            break
    if last is None:
        sel = np.array(sel[:n], int)
        return X[sel], F[sel], CV[sel]
    if len(sel) == n:
        sel = np.array(sel, int)
        return X[sel], F[sel], CV[sel]
    cand = sel + last
    Fc = F[cand]
    feas = CV[cand] <= 1e-9
    ideal = Fc[feas].min(0) if feas.any() else Fc.min(0)
    nadir = Fc[feas].max(0) if feas.any() else Fc.max(0)
    z = np.where(nadir > ideal, nadir - ideal, 1.0)
    Fn = (Fc - ideal) / z
    a, dmin = assoc(Fn, rd)
    nsel = len(sel)
    niche = np.zeros(len(rd), int)
    for k in a[:nsel]:
        niche[k] += 1
    chosen = list(range(nsel))
    pool = list(range(nsel, len(cand)))
    need = n - nsel
    while need > 0 and pool:
        ks = np.unique(a[pool])
        kmin = ks[np.argmin(niche[ks])]
        members = [j for j in pool if a[j] == kmin]
        j = min(members, key=lambda t: dmin[t])
        chosen.append(j); pool.remove(j); niche[kmin] += 1; need -= 1
    idx = np.array([cand[i] for i in chosen], int)
    return X[idx], F[idx], CV[idx]
