# -*- coding: utf-8 -*-
"""Ground-truth verification of the ETC optimisation against the exact
1,512-design grid (reduced-order simulator outputs), plus representative
Pareto-optimal design tables. Honest treatment: efficiency agreement is tight;
pumping power is a trend off-grid because Wp scales near-cubically with V."""
import json, glob, numpy as np, pandas as pd
import problems as PB
from problems import HYBRIDS, BASEFLUIDS
BASE = PB.BASE
WLEV = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
SLEV = np.array([25, 50, 75]); VLEV = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])


def snap(v, lev):
    return lev[np.argmin(np.abs(lev - v))]


def pooled_front(op, algo):
    Fs, Xs = [], []
    for fp in glob.glob(BASE + "/results/fronts/etc_%s__%s__*.npz" % (op, algo)):
        d = np.load(fp); Fs.append(d["F"]); Xs.append(d["X"])
    if not Fs:
        return None, None
    F = np.vstack(Fs); X = np.vstack(Xs)
    from metrics import nd_mask
    m = nd_mask(F)
    return F[m], X[m]


def verify(op="primary", algo="amh_nsga3"):
    grid = pd.read_csv(BASE + "/results/grid_%s.csv" % op)
    key = grid.set_index(["hybrid_pair", "base_fluid", "w_pct", "comp1_share_pct", "V_Lmin"])
    F, X = pooled_front(op, algo)
    eta_p = -F[:, 0]; wp_p = F[:, 1]; nu_p = -F[:, 2]
    rows = []
    for i in range(len(X)):
        h = HYBRIDS[int(np.clip(np.floor(X[i, 0]), 0, 2))]
        b = BASEFLUIDS[int(np.clip(np.floor(X[i, 1]), 0, 2))]
        w = snap(X[i, 2], WLEV); s = snap(X[i, 3], SLEV); v = snap(X[i, 4], VLEV)
        try:
            g = key.loc[(h, b, w, s, v)]
            rows.append((eta_p[i], g.eta_thermal, wp_p[i], g.Wp_W, nu_p[i], g.Nu))
        except KeyError:
            continue
    R = np.array(rows)
    eta_err = np.abs(R[:, 0] - R[:, 1]) / R[:, 1] * 100
    wp_err = np.abs(R[:, 2] - R[:, 3]) / np.clip(R[:, 3], 1e-6, None) * 100
    nu_err = np.abs(R[:, 4] - R[:, 5]) / R[:, 5] * 100
    out = dict(op=op, algo=algo, n_front=int(len(F)), n_snapped=int(len(R)),
               eta_mae_pct=float(eta_err.mean()), eta_max_pct=float(eta_err.max()),
               nu_mae_pct=float(nu_err.mean()),
               wp_mae_pct=float(wp_err.mean()), wp_max_pct=float(wp_err.max()),
               surrogate_eff_best=float(eta_p.max()),
               exact_eff_best=float(grid.eta_thermal.max()))
    return out, F, X


def design_table(op="primary", algo="amh_nsga3"):
    F, X = pooled_front(op, algo)
    eta = -F[:, 0]; wp = F[:, 1]; nu = -F[:, 2]
    picks = {"max efficiency": int(np.argmax(eta)), "min pumping power": int(np.argmin(wp)),
             "max Nusselt": int(np.argmax(nu))}
    # knee: closest to ideal in normalised space
    A = np.column_stack([-eta, wp, -nu]); An = (A - A.min(0)) / (A.max(0) - A.min(0) + 1e-9)
    picks["balanced knee"] = int(np.argmin(np.linalg.norm(An, axis=1)))
    rows = []
    for lab, i in picks.items():
        rows.append(dict(case=lab, hybrid_pair=HYBRIDS[int(np.clip(np.floor(X[i, 0]), 0, 2))],
                         base_fluid=BASEFLUIDS[int(np.clip(np.floor(X[i, 1]), 0, 2))],
                         w_pct=round(float(X[i, 2]), 3), s1_pct=round(float(X[i, 3]), 1),
                         V_Lmin=round(float(X[i, 4]), 3), eta=round(float(eta[i]), 4),
                         Wp_W=round(float(wp[i]), 4), Nu=round(float(nu[i]), 2)))
    return pd.DataFrame(rows)


def main():
    res = {}
    for op in ["primary", "robust"]:
        v, F, X = verify(op, "amh_nsga3")
        res[op] = v
        design_table(op).to_csv(BASE + "/results/pareto_designs_%s.csv" % op, index=False)
    json.dump(res, open(BASE + "/results/verification.json", "w"), indent=2)
    for op in res:
        v = res[op]
        print("%s: front=%d eta_MAE=%.3f%% eta_max=%.3f%% Nu_MAE=%.2f%% Wp_MAE=%.1f%% (trend) effbest surr=%.4f exact=%.4f"
              % (op, v["n_front"], v["eta_mae_pct"], v["eta_max_pct"], v["nu_mae_pct"],
                 v["wp_mae_pct"], v["surrogate_eff_best"], v["exact_eff_best"]), flush=True)
    print("\nRepresentative Pareto designs (primary):")
    print(design_table("primary").to_string(index=False))


if __name__ == "__main__":
    main()
