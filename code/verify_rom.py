# -*- coding: utf-8 -*-
"""Continuous ground-truth verification: re-evaluate the surrogate-driven Pareto
archive at its actual continuous coordinates with the reconstructed ROM, and
report e_exact (surrogate vs ROM) and e_grid (snap to nearest grid) separately."""
import json, glob, numpy as np, pandas as pd, joblib
import rom
from metrics import nd_mask
from problems import HYBRIDS, BASEFLUIDS, NUM, CAT, OPS
BASE = "/sessions/friendly-festive-planck/mnt/outputs"
WLEV = np.array([0.25,0.5,1.0,1.5,2.0,2.5,3.0]); SLEV=np.array([25,50,75]); VLEV=np.array([0.5,1,1.5,2,3,4,5,6])
def snap(v, lev): return lev[np.argmin(np.abs(lev[:,None]-np.atleast_1d(v)),axis=0)]

def pooled(op, algo="amh_nsga3"):
    Fs,Xs=[],[]
    for fp in glob.glob(BASE+"/results/fronts/etc_%s__%s__*.npz"%(op,algo)):
        d=np.load(fp); Fs.append(d["F"]); Xs.append(d["X"])
    F=np.vstack(Fs); X=np.vstack(Xs); m=nd_mask(F); return F[m],X[m]

def decode(X):
    h=np.clip(np.floor(X[:,0]).astype(int),0,2); b=np.clip(np.floor(X[:,1]).astype(int),0,2)
    return np.array([HYBRIDS[i] for i in h]), np.array([BASEFLUIDS[i] for i in b])

def surr_pred(op, pairs, bfs, X):
    cond=OPS[op]; n=len(X)
    df=pd.DataFrame({"w_pct":X[:,2],"comp1_share_pct":X[:,3],"V_Lmin":X[:,4],
        "Ti_C":cond["Ti_C"],"Is_Wm2":cond["Is_Wm2"],"Ta_C":cond["Ta_C"],
        "hybrid_pair":pairs,"base_fluid":bfs})[NUM+CAT]
    out={}
    for t in ["eta_thermal","Wp_W","Nu","Re"]:
        out[t]=joblib.load(BASE+"/models/surr_%s.joblib"%t).predict(df)
    return out

def main():
    res={}
    for op in ["primary","robust"]:
        cond=OPS[op]; F,X=pooled(op); pairs,bfs=decode(X)
        # surrogate at continuous coords
        sp=surr_pred(op,pairs,bfs,X)
        # ROM at continuous coords
        rr=rom.rom_eval(pairs,bfs,X[:,2],X[:,3],X[:,4],cond["Ti_C"],cond["Is_Wm2"],cond["Ta_C"])
        # grid-snap exact
        grid=pd.read_csv(BASE+"/results/grid_%s.csv"%op)
        key=grid.set_index(["hybrid_pair","base_fluid","w_pct","comp1_share_pct","V_Lmin"])
        ws=snap(X[:,2],WLEV); ss=snap(X[:,3],SLEV); vs=snap(X[:,4],VLEV)
        eg_eta=[];eg_wp=[]
        for i in range(len(X)):
            try:
                g=key.loc[(pairs[i],bfs[i],ws[i],ss[i],vs[i])]; eg_eta.append(g.eta_thermal); eg_wp.append(g.Wp_W)
            except KeyError: eg_eta.append(np.nan); eg_wp.append(np.nan)
        eg_eta=np.array(eg_eta); eg_wp=np.array(eg_wp); ok=~np.isnan(eg_eta)
        def pe(a,b): return float(np.mean(np.abs((a-b)/np.clip(np.abs(b),1e-9,None)))*100)
        res[op]=dict(
            n_front=int(len(F)),
            e_exact_eta_mape=pe(sp["eta_thermal"],rr["eta"]), e_exact_eta_maxpct=float(np.max(np.abs((sp["eta_thermal"]-rr["eta"])/rr["eta"]))*100),
            e_exact_Nu_mape=pe(sp["Nu"],rr["Nu"]),
            e_exact_Wp_mape=pe(sp["Wp_W"],rr["Wp"]), e_exact_Wp_maxpct=float(np.max(np.abs((sp["Wp_W"]-rr["Wp"])/np.clip(rr["Wp"],1e-9,None)))*100),
            e_exact_Re_mape=pe(sp["Re"],rr["Re"]),
            e_grid_eta_mape=pe(sp["eta_thermal"][ok],eg_eta[ok]),
            Re_min=float(rr["Re"].min()), Re_max=float(rr["Re"].max()),
            surr_Re_max_abs_err=float(np.max(np.abs(sp["Re"]-rr["Re"]))))
        # ROM-verified Pareto front + design table (using ROM objectives)
        Fr=np.column_stack([-rr["eta"], rr["Wp"], -rr["Nu"]]); mr=nd_mask(Fr)
        eta=rr["eta"][mr]; wp=rr["Wp"][mr]; nu=rr["Nu"][mr]; Xr=X[mr]; pr=pairs[mr]; bf=bfs[mr]
        picks={"max efficiency":int(np.argmax(eta)),"min pumping power":int(np.argmin(wp)),"max Nusselt":int(np.argmax(nu))}
        A=np.column_stack([-eta,wp,-nu]); An=(A-A.min(0))/(A.max(0)-A.min(0)+1e-9); picks["balanced knee"]=int(np.argmin(np.linalg.norm(An,axis=1)))
        rows=[]
        for lab,i in picks.items():
            rows.append(dict(case=lab,hybrid_pair=pr[i],base_fluid=bf[i],w_pct=round(float(Xr[i,2]),3),
                s1_pct=round(float(Xr[i,3]),1),V_Lmin=round(float(Xr[i,4]),3),
                eta=round(float(eta[i]),4),Wp_W=round(float(wp[i]),4),Nu=round(float(nu[i]),2)))
        pd.DataFrame(rows).to_csv(BASE+"/results/pareto_designs_rom_%s.csv"%op,index=False)
    json.dump(res,open(BASE+"/results/verification_rom.json","w"),indent=2)
    for op in res:
        v=res[op]
        print("%s: front=%d  e_exact[eta MAPE=%.3f%% max=%.3f%% | Nu=%.3f%% | Wp MAPE=%.2f%% max=%.1f%% | Re=%.3f%%]  e_grid[eta=%.3f%%]"%(
            op,v["n_front"],v["e_exact_eta_mape"],v["e_exact_eta_maxpct"],v["e_exact_Nu_mape"],
            v["e_exact_Wp_mape"],v["e_exact_Wp_maxpct"],v["e_exact_Re_mape"],v["e_grid_eta_mape"]))
        print("    Re range on front [%.0f, %.0f]; max surrogate Re abs err=%.1f"%(v["Re_min"],v["Re_max"],v["surr_Re_max_abs_err"]))
    print("\nROM-verified representative designs (primary):")
    print(pd.read_csv(BASE+"/results/pareto_designs_rom_primary.csv").to_string(index=False))
if __name__=="__main__": main()
