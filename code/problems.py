# -*- coding: utf-8 -*-
"""Constrained mixed-variable ETC problem (surrogate objectives) plus a loader
for ZDT, DTLZ, CONSTR, TNK, OSY. The ETC objective uses a vectorised fast path
that reproduces the sklearn pipelines exactly but avoids per-call pandas cost."""
import numpy as np, pandas as pd, joblib
from pymoo.core.problem import Problem
from pymoo.problems import get_problem

BASE = "/sessions/friendly-festive-planck/mnt/outputs"
NUM = ["w_pct", "comp1_share_pct", "V_Lmin", "Ti_C", "Is_Wm2", "Ta_C"]
CAT = ["hybrid_pair", "base_fluid"]
HYBRIDS = ["Al2O3-Cu", "Graphene-TiO2", "MWCNT-Fe3O4"]
BASEFLUIDS = ["Distilled water", "EG/water 60:40", "Synthetic HTF oil"]
RE_MIN, RE_MAX = 47.2, 45837.3
OPS = {"primary": dict(Ti_C=40, Is_Wm2=1200, Ta_C=25),
       "robust":  dict(Ti_C=60, Is_Wm2=700,  Ta_C=25)}


class ETCProblem(Problem):
    def __init__(self, op="primary"):
        self.op = op; self.cond = OPS[op]
        xl = np.array([0.0, 0.0, 0.25, 25.0, 0.5])
        xu = np.array([2.9999, 2.9999, 3.0, 75.0, 6.0])
        super().__init__(n_var=5, n_obj=3, n_ieq_constr=2, xl=xl, xu=xu)
        self.cat_dims=(0,1); self.n_cat=3
        pipes = {t: joblib.load(BASE + "/models/surr_" + t + ".joblib")
                 for t in ["eta_thermal", "Wp_W", "Nu", "Re"]}
        self.pipes = pipes
        pre = pipes["eta_thermal"].named_steps["pre"]
        sc = pre.named_transformers_["num"]; ohe = pre.named_transformers_["cat"]
        self.mean = sc.mean_.astype(float); self.scale = sc.scale_.astype(float)
        cats_h = list(ohe.categories_[0]); cats_b = list(ohe.categories_[1])
        self.posh = np.array([cats_h.index(h) for h in HYBRIDS])
        self.posb = np.array([cats_b.index(b) for b in BASEFLUIDS])
        self.nh = len(cats_h); self.nb = len(cats_b)
        self.hgb = {t: pipes[t].named_steps["m"] for t in pipes}
        self.fixed = np.array([self.cond["Ti_C"], self.cond["Is_Wm2"], self.cond["Ta_C"]], float)

    def features(self, X):
        X = np.atleast_2d(np.asarray(X, float)); n = len(X)
        h = np.clip(np.floor(X[:, 0]).astype(int), 0, self.nh - 1)
        b = np.clip(np.floor(X[:, 1]).astype(int), 0, self.nb - 1)
        num = np.column_stack([X[:, 2], X[:, 3], X[:, 4],
                               np.full(n, self.fixed[0]), np.full(n, self.fixed[1]), np.full(n, self.fixed[2])])
        nums = (num - self.mean) / self.scale
        ohh = np.zeros((n, self.nh)); ohh[np.arange(n), self.posh[h]] = 1.0
        ohb = np.zeros((n, self.nb)); ohb[np.arange(n), self.posb[b]] = 1.0
        return np.hstack([nums, ohh, ohb])

    def predict_all(self, X):
        feat = self.features(X)
        return (self.hgb["eta_thermal"].predict(feat), self.hgb["Wp_W"].predict(feat),
                self.hgb["Nu"].predict(feat), self.hgb["Re"].predict(feat))

    def decode(self, X):
        X = np.atleast_2d(X)
        h = np.clip(np.floor(X[:, 0]).astype(int), 0, 2)
        b = np.clip(np.floor(X[:, 1]).astype(int), 0, 2)
        return pd.DataFrame({
            "w_pct": X[:, 2], "comp1_share_pct": X[:, 3], "V_Lmin": X[:, 4],
            "Ti_C": self.cond["Ti_C"], "Is_Wm2": self.cond["Is_Wm2"], "Ta_C": self.cond["Ta_C"],
            "hybrid_pair": [HYBRIDS[i] for i in h], "base_fluid": [BASEFLUIDS[i] for i in b]})[NUM + CAT]

    def _evaluate(self, X, out, *args, **kwargs):
        eta, wp, nu, re = self.predict_all(X)
        out["F"] = np.column_stack([-eta, wp, -nu])
        out["G"] = np.column_stack([RE_MIN - re, re - RE_MAX])


def etc_obj_scales(op="primary"):
    g = pd.read_csv(BASE + "/results/grid_" + op + ".csv")
    F = np.column_stack([-g.eta_thermal, g.Wp_W, -g.Nu])
    return F.min(0), F.max(0)


class ConstrEx(Problem):
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, n_ieq_constr=2,
                         xl=np.array([0.1, 0.0]), xu=np.array([1.0, 5.0]))

    def _evaluate(self, X, out, *a, **k):
        x1, x2 = X[:, 0], X[:, 1]
        out["F"] = np.column_stack([x1, (1.0 + x2) / x1])
        out["G"] = np.column_stack([6.0 - x2 - 9.0 * x1, 1.0 + x2 - 9.0 * x1])


BENCH_2OBJ = ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"]
BENCH_3OBJ = ["dtlz1", "dtlz2", "dtlz3", "dtlz4"]
BENCH_CON = ["constr", "tnk", "osy"]
BENCH_ALL = BENCH_2OBJ + BENCH_3OBJ + BENCH_CON
ANALYTIC_PF = set(BENCH_2OBJ + BENCH_3OBJ)


def make_problem(name):
    if name in ("etc_primary", "etc_robust"):
        from rom_problem import ETCProblemROM
        return ETCProblemROM(op=name.split("_")[1])
    if name in ("etc_primary_surr", "etc_robust_surr"):
        return ETCProblem(op=name.split("_")[1])
    if name == "constr":
        return ConstrEx()
    return get_problem(name)


def true_pf(name):
    if name in ("etc_primary", "etc_robust"):
        op = name.split("_")[1]
        pf = pd.read_csv(BASE + "/results/exact_pareto_" + op + ".csv")
        return np.column_stack([-pf.eta_thermal, pf.Wp_W, -pf.Nu])
    if name not in ANALYTIC_PF:
        return None
    p = make_problem(name)
    try:
        if name.startswith("dtlz"):
            from pymoo.util.ref_dirs import get_reference_directions
            rd = get_reference_directions("das-dennis", 3, n_partitions=20)
            return p.pareto_front(rd)
        return p.pareto_front()
    except Exception:
        return None
