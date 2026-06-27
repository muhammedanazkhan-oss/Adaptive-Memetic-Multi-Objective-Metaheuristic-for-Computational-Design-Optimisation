# -*- coding: utf-8 -*-
"""Publication-quality figure set (300 dpi, colour-blind-safe)."""
import os, json, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import problems as PB
from config import ALGOS, ALGO_LABEL

BASE = PB.BASE
FIG = BASE + "/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 120, "savefig.dpi": 300,
                     "axes.axisbelow": True})
# colour-blind-safe 9 colours (Tol + Wong)
PAL = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77",
       "#CC6677", "#AA4499", "#882255"]
CMAP = {a: PAL[i] for i, a in enumerate(ALGOS)}
MK = ["o", "s", "^", "v", "D", "P", "X", "*", "h"]
MKMAP = {a: MK[i] for i, a in enumerate(ALGOS)}


def savef(fig, name):
    fig.tight_layout(); fig.savefig(FIG + "/" + name + ".png", bbox_inches="tight")
    fig.savefig(FIG + "/" + name + ".pdf", bbox_inches="tight"); plt.close(fig)
    print("fig:", name, flush=True)


def fig_surrogate_parity():
    import joblib
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(BASE + "/results/model_data.csv")
    NUM = ["w_pct", "comp1_share_pct", "V_Lmin", "Ti_C", "Is_Wm2", "Ta_C"]; CAT = ["hybrid_pair", "base_fluid"]
    idx = np.arange(len(df)); tr, te = train_test_split(idx, test_size=0.3, random_state=42); _, te = train_test_split(te, test_size=0.5, random_state=42)
    tg = [("eta_thermal", "Thermal efficiency"), ("Wp_W", "Pumping power (W)"), ("Nu", "Nusselt number"), ("Re", "Reynolds number")]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for k, (t, lab) in enumerate(tg):
        p = joblib.load(BASE + "/models/surr_%s.joblib" % t)
        y = df[t].values[te]; yh = p.predict(df[NUM + CAT].iloc[te])
        ax[k].scatter(y, yh, s=4, c=PAL[k], alpha=0.4, edgecolors="none")
        lo, hi = min(y.min(), yh.min()), max(y.max(), yh.max())
        ax[k].plot([lo, hi], [lo, hi], "k--", lw=1)
        from sklearn.metrics import r2_score
        ax[k].set_title("%s\n$R^2$=%.5f" % (lab, r2_score(y, yh)))
        ax[k].set_xlabel("simulated"); ax[k].set_ylabel("surrogate")
    savef(fig, "fig_surrogate_parity")


def fig_screening():
    s = json.load(open(BASE + "/results/screening_op.json"))
    DV = ["hybrid_pair", "base_fluid", "w_pct", "comp1_share_pct", "V_Lmin"]
    OBJ = ["eta_thermal", "Wp_W", "Nu"]; OL = ["Thermal eff.", "Pumping power", "Nusselt"]
    x = np.arange(len(DV)); w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, o in enumerate(OBJ):
        ax.bar(x + (k - 1) * w, [s[o][v] for v in DV], w, label=OL[k], color=PAL[[3, 6, 1][k]])
    ax.set_xticks(x); ax.set_xticklabels(["hybrid pair", "base fluid", "weight frac.", "comp-1 share", "flow rate"], rotation=20)
    ax.set_ylabel("main-effect variance fraction $\\eta^2$"); ax.legend()
    ax.set_title("Decision-variable screening at the primary operating point")
    savef(fig, "fig_screening")


def _curve(prob, metric, ax):
    c = pd.read_csv(BASE + "/results/curves.csv")
    c = c[c.problem == prob]
    col = "hv" if metric == "HV" else "igd"
    for a in ALGOS:
        s = c[c.algo == a]
        if len(s) == 0:
            continue
        g = s.groupby("ms")[col].agg(["mean", "std"]).reset_index().sort_values("ms")
        x = g["ms"].to_numpy(); y = g["mean"].to_numpy(); sd = g["std"].to_numpy()
        if x.shape[0] < 2:
            continue
        ax.plot(x, y, color=CMAP[a], lw=1.6, label=ALGO_LABEL[a])
        ax.fill_between(x, y - sd, y + sd, color=CMAP[a], alpha=0.12)
    ax.set_xlabel("function evaluations"); ax.set_ylabel(metric)
    ax.set_title("%s  -  %s" % (prob, metric))


def fig_convergence():
    probs = ["zdt1", "dtlz2", "etc_primary"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for j, pr in enumerate(probs):
        _curve(pr, "HV", ax[0, j]); _curve(pr, "IGD", ax[1, j])
        ax[1, j].set_yscale("log")
    ax[0, 0].legend(fontsize=7, ncol=2)
    savef(fig, "fig_convergence")


def fig_box_violin():
    df = pd.read_csv(BASE + "/results/runs.csv")
    for prob, tag in [("dtlz2", "dtlz2"), ("etc_primary", "etc")]:
        sub = df[df.problem == prob]
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
        for k, m in enumerate(["HV", "IGD", "GD", "SP"]):
            data = [sub[sub.algo == a][m].dropna().values for a in ALGOS]
            data = [d if len(d) else np.array([np.nan]) for d in data]
            bp = ax[k].boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
            for i, b in enumerate(bp["boxes"]):
                b.set_facecolor(CMAP[ALGOS[i]]); b.set_alpha(0.7)
            ax[k].set_xticks(range(1, len(ALGOS) + 1))
            ax[k].set_xticklabels([ALGO_LABEL[a] for a in ALGOS], rotation=90, fontsize=7)
            ax[k].set_title(m)
        fig.suptitle("Metric distributions over 30 trials  -  %s" % prob)
        savef(fig, "fig_box_%s" % tag)


def fig_pareto_etc():
    op = "primary"
    ex = pd.read_csv(BASE + "/results/exact_pareto_%s.csv" % op)
    # pick best algo front by lowest IGD (from agg)
    agg = pd.read_csv(BASE + "/results/agg_metrics.csv")
    a = agg[agg.problem == "etc_%s" % op].sort_values("IGD_mean").algo.values[0]
    f = np.load(BASE + "/results/fronts/etc_%s__%s__0.npz" % (op, a))
    F = f["F"]; X = f["X"]
    eta = -F[:, 0]; wp = F[:, 1]; nu = -F[:, 2]
    Vc = X[:, 4]
    fig = plt.figure(figsize=(14, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.scatter(ex.eta_thermal, ex.Wp_W, s=55, facecolors="none", edgecolors="0.4", label="exact grid front")
    sc = ax1.scatter(eta, wp, c=Vc, cmap="viridis", s=26, label="%s front" % ALGO_LABEL[a])
    ax1.set_xlabel("thermal efficiency"); ax1.set_ylabel("pumping power (W)")
    ax1.legend(); plt.colorbar(sc, ax=ax1, label="flow rate (L/min)")
    ax1.set_title("ETC Pareto front (primary OP)")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    p = ax2.scatter(eta, wp, nu, c=Vc, cmap="viridis", s=22)
    ax2.set_xlabel("eff."); ax2.set_ylabel("pump. (W)"); ax2.set_zlabel("Nu")
    plt.colorbar(p, ax=ax2, label="flow rate (L/min)", shrink=0.6)
    ax2.set_title("3-objective Pareto front")
    savef(fig, "fig_pareto_etc")


def fig_parallel_radviz():
    op = "primary"
    agg = pd.read_csv(BASE + "/results/agg_metrics.csv")
    a = agg[agg.problem == "etc_%s" % op].sort_values("IGD_mean").algo.values[0]
    f = np.load(BASE + "/results/fronts/etc_%s__%s__0.npz" % (op, a))
    F = f["F"]; eta = -F[:, 0]; wp = F[:, 1]; nu = -F[:, 2]
    A = np.column_stack([eta, wp, nu])
    An = (A - A.min(0)) / (A.max(0) - A.min(0) + 1e-9)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for i in range(len(An)):
        ax[0].plot([0, 1, 2], An[i], color=cm.viridis(An[i, 0]), alpha=0.5, lw=0.8)
    ax[0].set_xticks([0, 1, 2]); ax[0].set_xticklabels(["efficiency", "pumping power", "Nu"])
    ax[0].set_title("Parallel coordinates (normalised objectives)")
    # radviz
    m = An.shape[1]; ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    anchors = np.column_stack([np.cos(ang), np.sin(ang)])
    W = An / (An.sum(1, keepdims=True) + 1e-9)
    pts = W @ anchors
    sc = ax[1].scatter(pts[:, 0], pts[:, 1], c=eta, cmap="viridis", s=20)
    for k, lab in enumerate(["efficiency", "pumping", "Nu"]):
        ax[1].plot(*anchors[k], "ks"); ax[1].annotate(lab, anchors[k] * 1.1, ha="center")
    ax[1].set_title("RadViz of the Pareto set"); ax[1].set_aspect("equal"); ax[1].axis("off")
    plt.colorbar(sc, ax=ax[1], label="efficiency")
    savef(fig, "fig_parallel_radviz")


def fig_pvalue_heatmap():
    w = pd.read_csv(BASE + "/results/wilcoxon_HV.csv")
    n = len(ALGOS); M = np.ones((n, n))
    idx = {a: i for i, a in enumerate(ALGOS)}
    for _, r in w.iterrows():
        i, j = idx[r.algo_a], idx[r.algo_b]; M[i, j] = M[j, i] = r.p_holm
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M, cmap="RdYlGn_r", vmin=0, vmax=0.1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([ALGO_LABEL[a] for a in ALGOS], rotation=90, fontsize=8)
    ax.set_yticklabels([ALGO_LABEL[a] for a in ALGOS], fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=6)
    plt.colorbar(im, label="Holm-adjusted p (HV)"); ax.set_title("Pairwise Wilcoxon (HV), Holm-corrected")
    savef(fig, "fig_pvalue_heatmap")


def fig_cd_diagram():
    fr = json.load(open(BASE + "/results/friedman_bench.json"))
    ar = fr["pooled"]["avg_rank"]; cd = fr["pooled"]["CD"]
    items = sorted(ar.items(), key=lambda kv: kv[1])
    names = [i[0] for i in items]; ranks = [i[1] for i in items]
    k = len(names); lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(11, 4)); ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(-0.5, 2.2)
    ax.axis("off")
    ax.hlines(2.0, lo, hi, color="k", lw=1.5)
    for r in range(lo, hi + 1):
        ax.vlines(r, 1.95, 2.05, color="k"); ax.text(r, 2.12, str(r), ha="center", fontsize=9)
    half = (k + 1) // 2
    for n, (nm, rk) in enumerate(items):
        if n < half:
            ytxt = 1.7 - n * 0.22; xside = lo - 0.5
            ax.plot([rk, rk, xside], [2.0, ytxt, ytxt], color="k", lw=1.0)
            ax.text(xside - 0.05, ytxt, "%s (%.2f)" % (nm, rk), ha="right", va="center", fontsize=9)
        else:
            m = n - half; ytxt = 1.7 - (k - 1 - n) * 0.22; xside = hi + 0.5
            ax.plot([rk, rk, xside], [2.0, ytxt, ytxt], color="k", lw=1.0)
            ax.text(xside + 0.05, ytxt, "%s (%.2f)" % (nm, rk), ha="left", va="center", fontsize=9)
    # significance cliques: consecutive groups within CD
    level = 0.15; i = 0
    drawn = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd:
            j += 1
        if j > i:
            drawn.append((ranks[i], ranks[j]))
    yb = 1.78
    for a, b in drawn:
        ax.plot([a - 0.03, b + 0.03], [yb, yb], color="r", lw=3); yb -= 0.06
    ax.plot([lo, lo + cd], [2.35, 2.35], color="r", lw=3)
    ax.text(lo + cd / 2, 2.45, "CD = %.2f" % cd, ha="center", color="r", fontsize=10)
    ax.set_title("Critical-difference diagram (benchmark Friedman ranks, lower is better)", y=0.02)
    savef(fig, "fig_cd_diagram")


def fig_radar():
    agg = pd.read_csv(BASE + "/results/agg_metrics.csv")
    bench = PB.BENCH_ALL
    # mean rank per algo per metric over benchmark (1=best -> invert for radar so larger=better)
    from scipy.stats import rankdata
    METR = ["HV", "IGD", "GD", "SP"]; LOWER = {"HV": False, "IGD": True, "GD": True, "SP": True}
    score = {a: [] for a in ALGOS}
    for m in METR:
        Mv = np.full((len(ALGOS), len(bench)), np.nan)
        for j, pr in enumerate(bench):
            for i, a in enumerate(ALGOS):
                r = agg[(agg.problem == pr) & (agg.algo == a)]
                if len(r):
                    Mv[i, j] = r[m + "_mean"].values[0]
        ranks = np.vstack([rankdata(Mv[:, j]) if LOWER[m] else rankdata(-Mv[:, j]) for j in range(Mv.shape[1])]).T
        avg = np.nanmean(ranks, 1)
        for i, a in enumerate(ALGOS):
            score[a].append((len(ALGOS) + 1 - avg[i]) / len(ALGOS))  # 1=best
    ang = np.linspace(0, 2 * np.pi, len(METR), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(7.5, 7.5)); ax = fig.add_subplot(111, polar=True)
    for a in ALGOS:
        v = score[a] + score[a][:1]
        ax.plot(ang, v, color=CMAP[a], lw=1.6, label=ALGO_LABEL[a]); ax.fill(ang, v, color=CMAP[a], alpha=0.05)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(["HV", "IGD", "GD", "Spacing"])
    ax.set_title("Average benchmark performance (outer = better)"); ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    savef(fig, "fig_radar")


def fig_landscape():
    p = PB.ETCProblem("primary")
    V = np.linspace(0.5, 6.0, 60); W = np.linspace(0.25, 3.0, 60)
    VV, WW = np.meshgrid(V, W)
    n = VV.size
    # fix water (index0), hybrid Al2O3-Cu (0), share 50
    X = np.column_stack([np.zeros(n), np.zeros(n), WW.ravel(), np.full(n, 50.0), VV.ravel()])
    eta, wp, nu, re = p.predict_all(X)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, (Z, lab) in enumerate([(eta.reshape(VV.shape), "thermal efficiency"),
                                  (nu.reshape(VV.shape), "Nusselt number"),
                                  (wp.reshape(VV.shape), "pumping power (W)")]):
        c = ax[k].contourf(VV, WW, Z, levels=18, cmap="viridis")
        ax[k].set_xlabel("flow rate (L/min)"); ax[k].set_ylabel("weight fraction (%)")
        ax[k].set_title(lab); plt.colorbar(c, ax=ax[k])
    fig.suptitle("Objective landscapes over flow rate and weight fraction (distilled water, Al2O3-Cu)")
    savef(fig, "fig_landscape")


def fig_pop_evolution():
    # snapshots of the hybrid archive front over evaluations on ETC (rebuild quickly)
    import algos
    r = algos.run_hybrid("etc_primary", "nsga3", 42)
    # use curve milestones is scalar; instead rerun capturing few snapshots
    fig, ax = plt.subplots(figsize=(7, 5))
    ex = pd.read_csv(BASE + "/results/exact_pareto_primary.csv")
    ax.scatter(ex.eta_thermal, ex.Wp_W, s=40, facecolors="none", edgecolors="0.6", label="exact front")
    F = r["F"]; ax.scatter(-F[:, 0], F[:, 1], s=18, c=PAL[7], label="AMH final archive")
    ax.set_xlabel("thermal efficiency"); ax.set_ylabel("pumping power (W)")
    ax.set_title("Proposed hybrid: final archive vs exact front (ETC primary)"); ax.legend()
    savef(fig, "fig_pop_evolution")



def fig_logo():
    import json
    sm=json.load(open(BASE+"/results/surrogate_metrics.json"))
    lg=json.load(open(BASE+"/results/logo.json"))
    targets=["eta_thermal","Wp_W","Nu"]; lab=["Thermal eff.","Pumping power","Nusselt"]
    schemes=[("random",None),("hybrid_pair","leave-1 hybrid-pair"),("V_Lmin","leave-1 flow"),("base_fluid","leave-1 base-fluid")]
    fig,ax=plt.subplots(figsize=(8.5,4.2)); x=np.arange(len(targets)); w=0.2
    for j,(sc,nm) in enumerate(schemes):
        vals=[]
        for t in targets:
            if sc=="random": vals.append(sm[t]["test_R2"])
            else: vals.append(max(-1.0, lg.get(sc,{}).get(t,{}).get("mean_R2",np.nan)))
        ax.bar(x+(j-1.5)*w, vals, w, label=("random split" if sc=="random" else nm), color=PAL[[3,2,5,6][j]])
    ax.axhline(0,color="k",lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("mean R2 (clipped at -1)"); ax.set_ylim(-1.05,1.05)
    ax.set_title("Generalisation: random split vs leave-one-group-out"); ax.legend(fontsize=8,ncol=2)
    savef(fig,"fig_logo")


def fig_correlation():
    import json
    c=json.load(open(BASE+"/results/obj_correlation.json")); R=np.array(c["OP"]); L=c["labels"]
    fig,ax=plt.subplots(figsize=(4.8,4.2)); im=ax.imshow(R,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(L))); ax.set_yticks(range(len(L))); ax.set_xticklabels(L); ax.set_yticklabels(L)
    for i in range(len(L)):
        for k in range(len(L)): ax.text(k,i,"%.2f"%R[i,k],ha="center",va="center",fontsize=10)
    plt.colorbar(im,label="Pearson r"); ax.set_title("Objective correlations (primary OP)")
    savef(fig,"fig_correlation")


ALLFIGS = ["logo","correlation","surrogate_parity", "screening", "convergence", "box", "pareto_etc",
           "parallel_radviz", "pvalue_heatmap", "cd_diagram", "radar", "landscape", "pop_evolution"]


def main(which="all"):
    fns = {"logo": fig_logo, "correlation": fig_correlation, "surrogate_parity": fig_surrogate_parity, "screening": fig_screening,
           "convergence": fig_convergence, "box": fig_box_violin, "pareto_etc": fig_pareto_etc,
           "parallel_radviz": fig_parallel_radviz, "pvalue_heatmap": fig_pvalue_heatmap,
           "cd_diagram": fig_cd_diagram, "radar": fig_radar, "landscape": fig_landscape,
           "pop_evolution": fig_pop_evolution}
    todo = ALLFIGS if which == "all" else [which]
    for k in todo:
        try:
            fns[k]()
        except Exception as e:
            print("FIGERR", k, str(e)[:160], flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
