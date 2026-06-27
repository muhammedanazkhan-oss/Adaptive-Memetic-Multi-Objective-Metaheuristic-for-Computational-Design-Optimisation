# -*- coding: utf-8 -*-
"""Assemble paper-ready result tables (CSV) from the campaign outputs."""
import json, numpy as np, pandas as pd
import problems as PB
from config import ALGOS, ALGO_LABEL
BASE = PB.BASE
agg = pd.read_csv(BASE + "/results/agg_metrics.csv")
PLAB = {"zdt1": "ZDT1", "zdt2": "ZDT2", "zdt3": "ZDT3", "zdt4": "ZDT4", "zdt6": "ZDT6",
        "dtlz1": "DTLZ1", "dtlz2": "DTLZ2", "dtlz3": "DTLZ3", "dtlz4": "DTLZ4",
        "constr": "CONSTR", "tnk": "TNK", "osy": "OSY",
        "etc_primary": "ETC (primary)", "etc_robust": "ETC (robust)"}


def metric_table(metric, probs):
    rows = []
    for pr in probs:
        row = {"Problem": PLAB[pr]}
        for a in ALGOS:
            s = agg[(agg.problem == pr) & (agg.algo == a)]
            if len(s):
                row[ALGO_LABEL[a]] = "%.4f±%.4f" % (s[metric + "_mean"].values[0], s[metric + "_std"].values[0])
            else:
                row[ALGO_LABEL[a]] = "-"
        rows.append(row)
    return pd.DataFrame(rows)


bench = PB.BENCH_ALL
allp = bench + ["etc_primary", "etc_robust"]
for m in ["HV", "IGD", "GD", "SP"]:
    metric_table(m, allp).to_csv(BASE + "/results/table_%s.csv" % m, index=False)

# Friedman ranks table
frb = json.load(open(BASE + "/results/friedman_bench.json"))
fra = json.load(open(BASE + "/results/friedman_all.json"))
rk = []
for a in ALGOS:
    L = ALGO_LABEL[a]
    rk.append(dict(Algorithm=L, rank_benchmark=round(frb["pooled"]["avg_rank"][L], 3),
                   rank_all=round(fra["pooled"]["avg_rank"][L], 3)))
rkdf = pd.DataFrame(rk).sort_values("rank_benchmark")
rkdf.to_csv(BASE + "/results/table_friedman_ranks.csv", index=False)

# per-metric Friedman summary
pm = []
for m in ["HV", "IGD", "GD", "SP"]:
    d = frb["per_metric"][m]
    pm.append(dict(metric=m, chi2=round(d.get("chi2", float("nan")), 2),
                   p=d.get("p", float("nan")), n_blocks=d.get("n_blocks", 0)))
pd.DataFrame(pm).to_csv(BASE + "/results/table_friedman_permetric.csv", index=False)

# ETC summary (HV, IGD, n_nd, time)
etc = []
for op in ["etc_primary", "etc_robust"]:
    for a in ALGOS:
        s = agg[(agg.problem == op) & (agg.algo == a)]
        if len(s):
            etc.append(dict(OP=PLAB[op], Algorithm=ALGO_LABEL[a],
                            HV="%.4f±%.4f" % (s.HV_mean.values[0], s.HV_std.values[0]),
                            IGD="%.4f±%.4f" % (s.IGD_mean.values[0], s.IGD_std.values[0]),
                            time_s=round(s.time_s.values[0], 2)))
pd.DataFrame(etc).to_csv(BASE + "/results/table_etc.csv", index=False)

# surrogate accuracy
sm = json.load(open(BASE + "/results/surrogate_metrics.json"))
srow = [dict(Target=t, test_R2=round(sm[t]["test_R2"], 6), test_MAPE_pct=round(sm[t]["test_MAPE"], 3))
        for t in ["eta_thermal", "Wp_W", "Nu", "Re"]]
pd.DataFrame(srow).to_csv(BASE + "/results/table_surrogate.csv", index=False)

print("HEADLINE NUMBERS")
print("Pooled benchmark Friedman chi2=%.2f p=%.2e CD=%.3f N=%d" %
      (frb["pooled"]["chi2"], frb["pooled"]["p"], frb["pooled"]["CD"], frb["pooled"]["n_blocks"]))
print("Top-3 ranks:", rkdf.head(3).to_dict("records"))
print("per-metric p:", [(r["metric"], "%.2e" % r["p"]) for r in pm])
print("\nMean HV on benchmark (avg over 12 problems):")
for a in ALGOS:
    s = agg[(agg.problem.isin(bench)) & (agg.algo == a)]
    print("  %-13s HV=%.4f IGD=%.4f time=%.2fs" % (ALGO_LABEL[a], s.HV_mean.mean(), s.IGD_mean.mean(), s.time_s.mean()))
