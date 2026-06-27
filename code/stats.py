# -*- coding: utf-8 -*-
"""Aggregate the 30-trial campaign and run the statistical comparison:
per-(problem,algo) best/mean/median/std; Friedman test over problem-by-metric
blocks; Nemenyi critical-difference; pairwise Wilcoxon signed-rank with Holm
correction. HV is maximised; IGD/GD/SP are minimised."""
import json, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from config import ALGOS, ALGO_LABEL
import problems as PB

BASE = PB.BASE
METRICS = ["HV", "IGD", "GD", "SP"]
LOWER_BETTER = {"HV": False, "IGD": True, "GD": True, "SP": True}
# Nemenyi q_alpha (alpha=0.05, infinite df, /sqrt2) by number of algorithms
QA05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
        9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}


def load():
    df = pd.read_csv(BASE + "/results/runs.csv")
    return df


def aggregate(df, probs):
    rows = []
    for pr in probs:
        for a in ALGOS:
            s = df[(df.problem == pr) & (df.algo == a)]
            if len(s) == 0:
                continue
            r = dict(problem=pr, algo=a, n=len(s),
                     time_s=s.time_s.mean(), n_eval=int(s.n_eval.mean()))
            for m in METRICS:
                v = s[m].dropna().values
                if len(v) == 0:
                    continue
                r[m + "_best"] = float(v.max() if not LOWER_BETTER[m] else v.min())
                r[m + "_mean"] = float(np.mean(v))
                r[m + "_median"] = float(np.median(v))
                r[m + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


def rank_table(agg, probs, metric):
    """algos x problems matrix of mean metric, plus per-problem ranks (1=best)."""
    M = np.full((len(ALGOS), len(probs)), np.nan)
    for j, pr in enumerate(probs):
        for i, a in enumerate(ALGOS):
            row = agg[(agg.problem == pr) & (agg.algo == a)]
            if len(row) and (metric + "_mean") in row:
                M[i, j] = row[metric + "_mean"].values[0]
    ranks = np.full_like(M, np.nan)
    for j in range(M.shape[1]):
        col = M[:, j]
        if LOWER_BETTER[metric]:
            ranks[:, j] = rankdata(col)
        else:
            ranks[:, j] = rankdata(-col)
    return M, ranks


def friedman_and_cd(agg, probs):
    out = {}
    # pooled blocks: one block per (problem, metric); each block ranks the algos
    block_ranks = []
    per_metric = {}
    for m in METRICS:
        M, ranks = rank_table(agg, probs, m)
        # drop problems with any nan
        good = ~np.isnan(ranks).any(axis=0)
        R = ranks[:, good]
        per_metric[m] = dict(avg_rank={ALGO_LABEL[ALGOS[i]]: float(np.mean(R[i]))
                                       for i in range(len(ALGOS))})
        try:
            st, p = friedmanchisquare(*[R[i] for i in range(len(ALGOS))])
            per_metric[m]["chi2"] = float(st); per_metric[m]["p"] = float(p)
            per_metric[m]["n_blocks"] = int(R.shape[1])
        except Exception as e:
            per_metric[m]["error"] = str(e)
        for j in range(R.shape[1]):
            block_ranks.append(R[:, j])
    BR = np.array(block_ranks)  # (n_blocks, n_algos)
    avg = BR.mean(0)
    k = len(ALGOS); N = BR.shape[0]
    cd = QA05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
    st, p = friedmanchisquare(*[BR[:, i] for i in range(k)])
    out["pooled"] = dict(chi2=float(st), p=float(p), n_blocks=int(N), k=k, CD=float(cd),
                         avg_rank={ALGO_LABEL[ALGOS[i]]: float(avg[i]) for i in range(k)})
    out["per_metric"] = per_metric
    return out


def wilcoxon_holm(df, probs, metric="HV"):
    # paired per-problem mean metric, vectors length=len(probs); pairwise algo tests
    vec = {}
    for a in ALGOS:
        v = []
        for pr in probs:
            s = df[(df.problem == pr) & (df.algo == a)][metric].dropna()
            v.append(s.mean())
        vec[a] = np.array(v)
    pairs = []
    for i in range(len(ALGOS)):
        for j in range(i + 1, len(ALGOS)):
            a, b = ALGOS[i], ALGOS[j]
            x, y = vec[a], vec[b]
            ok = ~(np.isnan(x) | np.isnan(y))
            try:
                stat, p = wilcoxon(x[ok], y[ok])
            except Exception:
                p = 1.0
            pairs.append([a, b, float(p)])
    # Holm correction
    ps = np.array([p for _, _, p in pairs])
    order = np.argsort(ps); m = len(ps); adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * ps[idx]
        prev = max(prev, min(val, 1.0)); adj[idx] = prev
    for t, a in zip(pairs, adj):
        t.append(float(a))
    return pd.DataFrame(pairs, columns=["algo_a", "algo_b", "p_raw", "p_holm"])


def main():
    df = load()
    bench = [p for p in PB.BENCH_ALL]
    allp = bench + ["etc_primary", "etc_robust"]
    agg = aggregate(df, allp)
    agg.to_csv(BASE + "/results/agg_metrics.csv", index=False)

    fr_bench = friedman_and_cd(agg, bench)
    json.dump(fr_bench, open(BASE + "/results/friedman_bench.json", "w"), indent=2)
    fr_all = friedman_and_cd(agg, allp)
    json.dump(fr_all, open(BASE + "/results/friedman_all.json", "w"), indent=2)

    for m in METRICS:
        wilcoxon_holm(df, bench, m).to_csv(BASE + "/results/wilcoxon_%s.csv" % m, index=False)

    # decide better hybrid backbone on benchmark (avg rank over HV+IGD pooled)
    ar = fr_bench["pooled"]["avg_rank"]
    better = "amh_nsga3" if ar[ALGO_LABEL["amh_nsga3"]] <= ar[ALGO_LABEL["amh_moedo"]] else "amh_moedo"
    json.dump({"better_hybrid": better, "avg_ranks": ar},
              open(BASE + "/results/hybrid_choice.json", "w"), indent=2)

    print("=== Pooled benchmark Friedman ===")
    print("chi2=%.2f p=%.3g N=%d CD=%.3f" % (fr_bench["pooled"]["chi2"], fr_bench["pooled"]["p"],
                                             fr_bench["pooled"]["n_blocks"], fr_bench["pooled"]["CD"]))
    for a, r in sorted(fr_bench["pooled"]["avg_rank"].items(), key=lambda kv: kv[1]):
        print("  %-14s avg_rank=%.3f" % (a, r))
    print("better hybrid backbone:", better)


if __name__ == "__main__":
    main()
