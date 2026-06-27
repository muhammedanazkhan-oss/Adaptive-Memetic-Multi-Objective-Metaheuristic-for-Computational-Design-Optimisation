# -*- coding: utf-8 -*-
"""Archive-based multi-objective metaheuristics sharing one framework: external
Pareto archive, feasibility-first non-dominated sorting (pymoo C core), crowding
truncation and leader selection. Per-iteration operators follow the single-
objective Marine Predators Algorithm (MPA), Generalized Normal Distribution
Optimization (GNDO) and Exponential Distribution Optimizer (EDO)."""
import numpy as np
from math import gamma, pi
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
_NDS = NonDominatedSorting()


def evaluate(problem, X):
    out = {}
    problem._evaluate(np.asarray(X, float), out)
    F = np.asarray(out["F"], float)
    if "G" in out and out["G"] is not None and np.asarray(out["G"]).size:
        CV = np.sum(np.maximum(0.0, np.asarray(out["G"], float)), axis=1)
    else:
        CV = np.zeros(len(F))
    return F, CV


def crowding(F):
    F = np.asarray(F, float); n, m = F.shape
    if n == 0:
        return np.array([])
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        idx = np.argsort(F[:, k])
        d[idx[0]] = d[idx[-1]] = np.inf
        fmin, fmax = F[idx[0], k], F[idx[-1], k]
        rng = fmax - fmin if fmax > fmin else 1.0
        d[idx[1:-1]] += (F[idx[2:], k] - F[idx[:-2], k]) / rng
    return d


def constrained_fronts(F, CV):
    feas = CV <= 1e-9
    fronts = []
    if feas.any():
        fidx = np.where(feas)[0]
        for fr in _NDS.do(F[fidx]):
            fronts.append(fidx[np.asarray(fr, int)])
    if (~feas).any():
        iidx = np.where(~feas)[0]
        fronts.append(iidx[np.argsort(CV[iidx])])
    return fronts


def env_select(X, F, CV, n):
    sel = []
    for fr in constrained_fronts(F, CV):
        fr = np.asarray(fr, int)
        if len(sel) + len(fr) <= n:
            sel.extend(fr.tolist())
        else:
            need = n - len(sel)
            if np.all(CV[fr] <= 1e-9):
                order = np.argsort(-crowding(F[fr]))
            else:
                order = np.argsort(CV[fr])
            sel.extend(fr[order[:need]].tolist())
            break
        if len(sel) >= n:
            break
    sel = np.array(sel[:n], int)
    return X[sel], F[sel], CV[sel]


def archive_update(aX, aF, aCV, X, F, CV, cap):
    if aX is None:
        bX, bF, bCV = X, F, CV
    else:
        bX = np.vstack([aX, X]); bF = np.vstack([aF, F]); bCV = np.concatenate([aCV, CV])
    feas = bCV <= 1e-9
    if feas.sum() == 0:
        order = np.argsort(bCV)[:cap]
        return bX[order], bF[order], bCV[order]
    bX, bF, bCV = bX[feas], bF[feas], bCV[feas]
    f0 = _NDS.do(bF, only_non_dominated_front=True)
    aX, aF, aCV = bX[f0], bF[f0], bCV[f0]
    _, u = np.unique(np.round(aF, 8), axis=0, return_index=True)
    aX, aF, aCV = aX[u], aF[u], aCV[u]
    if len(aX) > cap:
        keep = np.argsort(-crowding(aF))[:cap]
        aX, aF, aCV = aX[keep], aF[keep], aCV[keep]
    return aX, aF, aCV


def pick_leaders(aF, n, rng):
    cd = crowding(aF)
    cd = np.where(np.isinf(cd), np.nanmax(cd[np.isfinite(cd)]) + 1 if np.isfinite(cd).any() else 1.0, cd)
    p = cd + 1e-6; p = p / p.sum()
    return rng.choice(len(aF), size=n, replace=True, p=p)


def repair(X, xl, xu):
    return np.clip(X, xl, xu)


def levy(n, d, rng, beta=1.5):
    sig = (gamma(1 + beta) * np.sin(pi * beta / 2) /
           (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sig, (n, d)); v = rng.normal(0, 1, (n, d))
    return u / np.abs(v) ** (1 / beta)


def step_mompa(X, E, it, maxit, xl, xu, rng):
    n, d = X.shape
    P = 0.5; FADs = 0.2
    CF = (1 - it / maxit) ** (2 * it / maxit)
    R = rng.random((n, d)); new = X.copy()
    if it < maxit / 3:
        RB = rng.normal(0, 1, (n, d))
        new = X + P * R * (RB * (E - RB * X))
    elif it < 2 * maxit / 3:
        half = n // 2
        RL = levy(n, d, rng)
        new[:half] = X[:half] + P * R[:half] * (RL[:half] * (E[:half] - RL[:half] * X[:half]))
        RB = rng.normal(0, 1, (n, d))
        new[half:] = E[half:] + P * CF * (RB[half:] * (RB[half:] * E[half:] - X[half:]))
    else:
        RL = levy(n, d, rng)
        new = E + P * CF * (RL * (RL * E - X))
    if rng.random() < FADs:
        U = (rng.random((n, d)) < FADs).astype(float)
        new = new + CF * ((xl + rng.random((n, d)) * (xu - xl)) * U)
    else:
        r = rng.random()
        i1 = rng.permutation(n); i2 = rng.permutation(n)
        new = new + (FADs * (1 - r) + r) * (X[i1] - X[i2])
    return repair(new, xl, xu)


def step_gndo(X, E, it, maxit, xl, xu, rng):
    n, d = X.shape
    Xmean = X.mean(0)
    new = X.copy(); alpha = rng.random(n)
    for i in range(n):
        if alpha[i] > 0.5:
            mu = (X[i] + E[i] + Xmean) / 3.0
            delta = np.sqrt(((X[i] - mu) ** 2 + (E[i] - mu) ** 2 + (Xmean - mu) ** 2) / 3.0)
            eta = np.sqrt(-np.log(rng.random(d) + 1e-12)) * np.cos(2 * pi * rng.random(d))
            new[i] = mu + delta * eta
        else:
            a, b, c = rng.choice(n, 3, replace=False)
            v1 = X[a] - X[b] if rng.random() < 0.5 else X[a] - X[c]
            new[i] = X[i] + rng.random() * np.abs(rng.normal(0, 1, d)) * v1
    return repair(new, xl, xu)


def step_edo(X, E, F, CV, it, maxit, xl, xu, rng):
    n, d = X.shape
    Xmean = X.mean(0)
    order = np.lexsort((F.sum(1), CV))
    rank = np.empty(n, int); rank[order] = np.arange(n)
    winners = rank < n / 2
    new = X.copy(); a = 1.0 - it / maxit
    for i in range(n):
        expo = rng.exponential(1.0, d)
        if winners[i]:
            new[i] = E[i] + a * expo * (E[i] - X[i]) - a * (X[i] - Xmean)
        else:
            phi = rng.exponential(1.0, d)
            new[i] = X[i] + a * phi * (Xmean - X[i]) + a * expo * (E[i] - Xmean)
    return repair(new, xl, xu)
