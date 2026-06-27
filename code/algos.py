# -*- coding: utf-8 -*-
"""Unified drivers for every optimiser. All share one problem-evaluation path,
one evaluation budget (MAXFE) and inline normalised HV/IGD at 25 milestones plus
final HV/IGD/GD/spacing. NSGA-II/III and SPEA2 use pymoo; MOEA/D (Tchebycheff,
DE, constraint-domination), MOEDO, MOMPA, MOGNDO and the AMH hybrid are custom."""
import time, numpy as np
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.callback import Callback
from pymoo.termination.max_eval import MaximumFunctionCallTermination
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd import GD
import moh, genops
from metrics import norm, spacing
from config import problem_setup, load_ref


def _hv_igd(Fraw, zmin, zmax, pf, ref=1.1):
    if Fraw is None or len(Fraw) == 0:
        return 0.0, float("nan")
    Fn = norm(Fraw, zmin, zmax)
    hv = float(Hypervolume(ref_point=np.full(Fn.shape[1], ref))(Fn))
    igd = float(IGD(pf)(Fn)) if pf is not None else float("nan")
    return hv, igd


def _final(Fraw, zmin, zmax, pf, ref=1.1):
    m = dict(HV=0.0, IGD=float("nan"), GD=float("nan"), SP=float("nan"),
             n_nd=int(0 if Fraw is None else len(Fraw)))
    if Fraw is None or len(Fraw) == 0:
        return m
    Fn = norm(Fraw, zmin, zmax); rp = np.full(Fn.shape[1], ref)
    m["HV"] = float(Hypervolume(ref_point=rp)(Fn))
    if pf is not None:
        m["IGD"] = float(IGD(pf)(Fn)); m["GD"] = float(GD(pf)(Fn))
    m["SP"] = spacing(Fn); m["n_nd"] = int(len(Fn))
    return m


def improvement_flags(F, CV, oF, oCV):
    of = oCV <= 1e-9; pf_ = CV <= 1e-9
    dom = np.all(oF <= F, axis=1) & np.any(oF < F, axis=1)
    return np.where(of & pf_, dom, np.where(of & ~pf_, True,
                    np.where(~of & ~pf_, oCV < CV, False)))


def _record(curve, ms, mi, ne, aF, zmin, zmax, pf):
    while mi[0] < len(ms) and ne >= ms[mi[0]]:
        hv, igd = _hv_igd(aF, zmin, zmax, pf)
        curve.append((int(ms[mi[0]]), int(ne), hv, igd)); mi[0] += 1


# ------------------------------- pymoo baselines ------------------------------
def _build(name, pop, rd):
    if name == "nsga2":
        return NSGA2(pop_size=pop)
    if name == "nsga3":
        return NSGA3(ref_dirs=rd)
    if name == "spea2":
        return SPEA2(pop_size=pop)
    raise ValueError(name)


class _Rec(Callback):
    def __init__(self, ms, zmin, zmax, pf):
        super().__init__(); self.ms = list(ms); self.i = 0
        self.zmin, self.zmax, self.pf = zmin, zmax, pf; self.curve = []; self.ne = 0

    def notify(self, algo):
        self.ne = algo.evaluator.n_eval
        while self.i < len(self.ms) and self.ne >= self.ms[self.i]:
            F = algo.opt.get("F")
            hv, igd = _hv_igd(F, self.zmin, self.zmax, self.pf)
            self.curve.append((int(self.ms[self.i]), int(self.ne), hv, igd)); self.i += 1


def run_pymoo(name, algo_name, seed):
    p, rd, pop, maxfe, ms = problem_setup(name)
    pf, zmin, zmax = load_ref(name)
    cb = _Rec(ms, zmin, zmax, pf)
    t0 = time.time()
    res = minimize(p, _build(algo_name, pop, rd),
                   MaximumFunctionCallTermination(maxfe), seed=int(seed),
                   callback=cb, verbose=False)
    dt = time.time() - t0
    F = res.F; X = res.X
    if F is None or len(F) == 0:
        F = np.empty((0, p.n_obj)); X = np.empty((0, p.n_var))
    F = np.atleast_2d(F); X = np.atleast_2d(X)
    fin = _final(F, zmin, zmax, pf); fin["time_s"] = dt; fin["n_eval"] = int(cb.ne)
    return dict(F=F, X=X, final=fin, curve=cb.curve)


# --------------------------------- MOEA/D-DE ----------------------------------
def run_moead(name, seed, T=15, CR=0.9, Fde=0.5):
    p, rd, pop, maxfe, ms = problem_setup(name)
    pf, zmin, zmax = load_ref(name); xl, xu = p.xl, p.xu
    rng = np.random.default_rng(int(seed))
    W = np.clip(rd.astype(float), 1e-6, None); N = len(W); d = p.n_var
    D = ((W[:, None, :] - W[None, :, :]) ** 2).sum(-1)
    B = np.argsort(D, axis=1)[:, :T]
    X = xl + rng.random((N, d)) * (xu - xl)
    F, CV = moh.evaluate(p, X); ne = N
    z = F[CV <= 1e-9].min(0) if (CV <= 1e-9).any() else F.min(0)
    aX, aF, aCV = moh.archive_update(None, None, None, X, F, CV, pop)
    curve = []; mi = [0]; t0 = time.time()
    while ne < maxfe:
        Y = X.copy()
        for i in range(N):
            r = B[i][rng.choice(len(B[i]), 3, replace=False)]
            v = X[r[0]] + Fde * (X[r[1]] - X[r[2]])
            m = rng.random(d) < CR; m[rng.integers(d)] = True
            Y[i] = np.where(m, v, X[i])
        Y = genops.poly_mut(np.clip(Y, xl, xu), xl, xu, rng)
        FY, CVY = moh.evaluate(p, Y); ne += N
        feasY = CVY <= 1e-9
        if feasY.any():
            z = np.minimum(z, FY[feasY].min(0))
        for i in range(N):
            gy = np.max(W[B[i]] * np.abs(FY[i] - z), axis=1)
            gj = np.max(W[B[i]] * np.abs(F[B[i]] - z), axis=1)
            cy, cj = CVY[i], CV[B[i]]
            better = np.where((cy <= 1e-9) & (cj <= 1e-9), gy <= gj,
                       np.where((cy <= 1e-9) & (cj > 1e-9), True,
                       np.where((cy > 1e-9) & (cj > 1e-9), cy < cj, False)))
            for k, j in enumerate(B[i]):
                if better[k]:
                    X[j] = Y[i]; F[j] = FY[i]; CV[j] = CVY[i]
        aX, aF, aCV = moh.archive_update(aX, aF, aCV, Y, FY, CVY, pop)
        _record(curve, ms, mi, ne, aF, zmin, zmax, pf)
    fin = _final(aF, zmin, zmax, pf); fin["time_s"] = time.time() - t0; fin["n_eval"] = int(ne)
    return dict(F=aF, X=aX, final=fin, curve=curve)


# ------------------------------ custom metaheuristics -------------------------
def run_custom(name, kind, seed):
    p, rd, pop, maxfe, ms = problem_setup(name)
    pf, zmin, zmax = load_ref(name)
    rng = np.random.default_rng(int(seed)); xl, xu = p.xl, p.xu
    X = xl + rng.random((pop, p.n_var)) * (xu - xl)
    F, CV = moh.evaluate(p, X); ne = pop
    aX, aF, aCV = moh.archive_update(None, None, None, X, F, CV, pop)
    curve = []; mi = [0]; gen = max(1, maxfe // pop); it = 0; t0 = time.time()
    while ne < maxfe:
        E = aX[moh.pick_leaders(aF, pop, rng)]
        if kind == "mompa":
            nX = moh.step_mompa(X, E, it, gen, xl, xu, rng)
        elif kind == "gndo":
            nX = moh.step_gndo(X, E, it, gen, xl, xu, rng)
        else:
            nX = moh.step_edo(X, E, F, CV, it, gen, xl, xu, rng)
        nF, nCV = moh.evaluate(p, nX); ne += pop
        cX = np.vstack([X, nX]); cF = np.vstack([F, nF]); cCV = np.concatenate([CV, nCV])
        X, F, CV = moh.env_select(cX, cF, cCV, pop)
        aX, aF, aCV = moh.archive_update(aX, aF, aCV, nX, nF, nCV, pop)
        it += 1
        _record(curve, ms, mi, ne, aF, zmin, zmax, pf)
    fin = _final(aF, zmin, zmax, pf); fin["time_s"] = time.time() - t0; fin["n_eval"] = int(ne)
    return dict(F=aF, X=aX, final=fin, curve=curve)


# ------------------------------ proposed hybrid AMH ---------------------------
from pymoo.algorithms.moo.nsga3 import NSGA3 as _NSGA3
from pymoo.core.population import Population as _Pop


def _cv_of(P):
    G = P.get("G")
    if G is not None and np.asarray(G).size:
        return np.sum(np.maximum(0.0, np.asarray(G, float)), axis=1)
    return np.zeros(len(P))


def _sa_trials(problem, base, baseF, baseCV, z, span, T, rng):
    """Generate SA trial designs: Gaussian step on continuous variables, a
    categorical jump on categorical variables. Returns trial X."""
    ls = len(base); xl, xu = problem.xl, problem.xu
    cat = set(getattr(problem, "cat_dims", ()))
    trial = base.copy()
    for d in range(problem.n_var):
        if d in cat:
            jump = rng.random(ls) < (0.20 * T)
            nlev = getattr(problem, "n_cat", 3)
            step = rng.integers(1, nlev, ls)
            newc = (np.floor(base[:, d]).astype(int) + step) % nlev + 0.5
            trial[:, d] = np.where(jump, newc, base[:, d])
        else:
            trial[:, d] = np.clip(base[:, d] + T * rng.normal(0, 1, ls) * 0.1 * (xu[d] - xl[d]), xl[d], xu[d])
    return trial


def _sa_accept(baseF, baseCV, tF, tCV, z, span, T, rng):
    """Metropolis acceptance on a random-weight Tchebycheff achievement function
    with feasibility-first handling. Returns boolean accept mask."""
    m = baseF.shape[1]
    lam = rng.random((len(baseF), m)); lam = lam / lam.sum(1, keepdims=True)
    g0 = np.max(lam * np.abs((baseF - z) / span), axis=1)
    g1 = np.max(lam * np.abs((tF - z) / span), axis=1)
    metro = (g1 <= g0) | (rng.random(len(g0)) < np.exp(-(g1 - g0) / max(T, 1e-6)))
    feas = (tCV <= 1e-9) | (tCV < baseCV)
    return metro & feas


def run_amh_nsga3(name, seed):
    """Proposed Adaptive Memetic Hybrid (AMH): NSGA-III reference-point global
    engine; per-generation simulated-annealing local refinement of the non-
    dominated archive with a random-weight Tchebycheff achievement function and
    Metropolis acceptance under an adaptive (cooling) temperature; a crowding-
    distance external archive returned as the solution set. Local-search
    evaluations are capped to the remaining budget."""
    p, rd, pop, maxfe, ms = problem_setup(name)
    pf, zmin, zmax = load_ref(name)
    algo = _NSGA3(ref_dirs=rd)
    algo.setup(p, termination=MaximumFunctionCallTermination(maxfe), seed=int(seed))
    rng = np.random.default_rng(int(seed) + 99)
    it = 0; gen = max(1, maxfe // pop); aX = aF = aCV = None
    curve = []; mi = [0]; t0 = time.time()
    while algo.has_next():
        off = algo.ask(); algo.evaluator.eval(p, off)
        aX, aF, aCV = moh.archive_update(aX, aF, aCV, off.get("X"), off.get("F"), _cv_of(off), pop)
        infills = off
        budget_left = maxfe - algo.evaluator.n_eval
        if aX is not None and len(aX) > 0 and budget_left > 0:
            T = max(1e-3, 1.0 - it / gen)
            ls = max(0, int(min(len(aX), 15, budget_left)))
            idx = rng.choice(len(aX), ls, replace=False)
            base = aX[idx]; baseF = aF[idx]; baseCV = aCV[idx]
            z = aF.min(0); nad = aF.max(0); span = np.where(nad > z, nad - z, 1.0)
            trial = _sa_trials(p, base, baseF, baseCV, z, span, T, rng)
            lp = _Pop.new(X=trial); algo.evaluator.eval(p, lp)
            acc = _sa_accept(baseF, baseCV, lp.get("F"), _cv_of(lp), z, span, T, rng)
            if acc.any():
                accP = lp[np.where(acc)[0]]
                aX, aF, aCV = moh.archive_update(aX, aF, aCV, accP.get("X"), accP.get("F"), _cv_of(accP), pop)
                infills = _Pop.merge(off, accP)
        algo.tell(infills=infills)
        it += 1
        _record(curve, ms, mi, algo.evaluator.n_eval, aF, zmin, zmax, pf)
    res = algo.result()
    if res.X is not None:
        FP = np.atleast_2d(res.F); XP = np.atleast_2d(res.X)
        aX, aF, aCV = moh.archive_update(aX, aF, aCV, XP, FP, np.zeros(len(FP)), max(pop, len(aF) + len(FP)))
    fin = _final(aF, zmin, zmax, pf); fin["time_s"] = time.time() - t0; fin["n_eval"] = int(algo.evaluator.n_eval)
    return dict(F=aF, X=aX, final=fin, curve=curve)


def run_hybrid(name, backbone, seed):
    """MOEDO-backbone AMH variant: exponential-distribution global engine with
    adaptive operator selection and the same SA local refinement."""
    p, rd, pop, maxfe, ms = problem_setup(name)
    pf, zmin, zmax = load_ref(name)
    rng = np.random.default_rng(int(seed)); xl, xu = p.xl, p.xu
    X = xl + rng.random((pop, p.n_var)) * (xu - xl)
    F, CV = moh.evaluate(p, X); ne = pop
    aX, aF, aCV = moh.archive_update(None, None, None, X, F, CV, pop)
    K = 3; prob = np.ones(K) / K; reward = np.ones(K); pmin = 0.1
    curve = []; mi = [0]; gen = max(1, maxfe // pop); it = 0; t0 = time.time(); op_hist = []
    while ne < maxfe:
        choice = rng.choice(K, size=pop, p=prob)
        g_off = genops.genetic_offspring(X, xl, xu, rng)
        d_off = genops.de_offspring(X, xl, xu, rng)
        E = aX[moh.pick_leaders(aF, pop, rng)]
        e_off = moh.step_edo(X, E, F, CV, it, gen, xl, xu, rng)
        off = X.copy()
        off[choice == 0] = g_off[choice == 0]; off[choice == 1] = d_off[choice == 1]; off[choice == 2] = e_off[choice == 2]
        oF, oCV = moh.evaluate(p, off); ne += pop
        better = improvement_flags(F, CV, oF, oCV)
        cred = np.array([better[choice == k].sum() / max(1, (choice == k).sum()) for k in range(K)])
        reward = 0.8 * reward + 0.2 * cred + 1e-6
        prob = pmin + (1 - K * pmin) * (reward / reward.sum()); prob = prob / prob.sum(); op_hist.append(prob.copy())
        aX, aF, aCV = moh.archive_update(aX, aF, aCV, off, oF, oCV, pop)
        cX = np.vstack([X, off]); cF = np.vstack([F, oF]); cCV = np.concatenate([CV, oCV])
        X, F, CV = moh.env_select(cX, cF, cCV, pop)
        budget_left = maxfe - ne
        if len(aX) > 0 and budget_left > 0:
            T = max(1e-3, 1 - it / gen); ls = max(0, int(min(len(aX), 15, budget_left)))
            idx = rng.choice(len(aX), ls, replace=False)
            base = aX[idx]; baseF = aF[idx]; baseCV = aCV[idx]
            z = aF.min(0); nad = aF.max(0); span = np.where(nad > z, nad - z, 1.0)
            trial = _sa_trials(p, base, baseF, baseCV, z, span, T, rng)
            tF, tCV = moh.evaluate(p, trial); ne += ls
            acc = _sa_accept(baseF, baseCV, tF, tCV, z, span, T, rng)
            if acc.any():
                aX, aF, aCV = moh.archive_update(aX, aF, aCV, trial[acc], tF[acc], tCV[acc], pop)
        it += 1
        _record(curve, ms, mi, ne, aF, zmin, zmax, pf)
    fin = _final(aF, zmin, zmax, pf); fin["time_s"] = time.time() - t0; fin["n_eval"] = int(ne)
    out = dict(F=aF, X=aX, final=fin, curve=curve)
    out["op_prob_final"] = (np.mean(op_hist[-10:], axis=0).tolist() if op_hist else None)
    return out


def run(name, algo, seed):
    if algo in ("nsga2", "nsga3", "spea2"):
        return run_pymoo(name, algo, seed)
    if algo == "moead":
        return run_moead(name, seed)
    if algo == "moedo":
        return run_custom(name, "edo", seed)
    if algo == "mompa":
        return run_custom(name, "mompa", seed)
    if algo == "mogndo":
        return run_custom(name, "gndo", seed)
    if algo == "amh_nsga3":
        return run_amh_nsga3(name, seed)
    if algo == "amh_moedo":
        return run_hybrid(name, "moedo", seed)
    raise ValueError(algo)
